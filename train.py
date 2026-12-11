
import time
import random
import numpy as np
import os
import itertools
import torch

from options.train_options import TrainOptions
from data import create_dataset
from models import create_model
from util.visualizer import Visualizer


if __name__ == '__main__':

    opt = TrainOptions().parse()

    # ---------------------------------------------------------
    # Reproducibility: initialize random generators
    # ---------------------------------------------------------

    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opt.seed)

    print('Random seed:', opt.seed)


    dataset = create_dataset(opt)
    dataset_size = len(dataset)

    model = create_model(opt)
    print('The number of training images = %d' % dataset_size)

    visualizer = Visualizer(opt)
    opt.visualizer = visualizer

    total_iters = 0

    # ---------------------------------------------------------
    # 1. Resume configuration
    # ---------------------------------------------------------

    final_epoch = opt.n_epochs + opt.n_epochs_decay

    if opt.resume_state and opt.continue_train:
        raise ValueError(
            'Use --resume_state without --continue_train.'
        )

    # ---------------------------------------------------------
    # 2. Initialize all model optimizers
    # ---------------------------------------------------------

    dataset.set_epoch(opt.epoch_count)

    data_iterator = iter(dataset)

    try:
        first_data = next(data_iterator)
    except StopIteration:
        raise RuntimeError('The training dataset is empty.')

    model.data_dependent_initialize(first_data)

    # Creates schedulers after all optimizers exist.
    model.setup(opt)

    model.parallelize()

    # ---------------------------------------------------------
    # 3. Restore full training state if requested
    # ---------------------------------------------------------

    if opt.resume_state:

        start_epoch, total_iters = model.load_training_state(
            opt.resume_state
        )

        if start_epoch < 1 or start_epoch > final_epoch + 1:
            raise ValueError(
                'Resume epoch is outside the configured training range.'
            )

        # Discard the initialization iterator.
        # RNG states have been restored from the checkpoint.
        del data_iterator
        del first_data

        print('Resuming from epoch:', start_epoch)
        print('Restored total iterations:', total_iters)

        first_epoch_iterator = False

    else:

        start_epoch = opt.epoch_count
        first_epoch_iterator = True

    optimize_time = 0.1
    times = []

    # ---------------------------------------------------------
    # 4. Main training loop
    # ---------------------------------------------------------

    for epoch in range(start_epoch, final_epoch + 1):

        epoch_start_time = time.time()
        iter_data_time = time.time()
        epoch_iter = 0

        visualizer.reset()

        dataset.set_epoch(epoch)

        # Reuse the first batch for fresh training.
        # For resumed training, create a new iterator.
        if first_epoch_iterator:

            epoch_data = itertools.chain(
                [first_data],
                data_iterator
            )

            first_epoch_iterator = False

        else:

            epoch_data = iter(dataset)

        for i, data in enumerate(epoch_data):

            iter_start_time = time.time()

            if total_iters % opt.print_freq == 0:
                t_data = iter_start_time - iter_data_time

            batch_size = data["A"].size(0)

            total_iters += batch_size
            epoch_iter += batch_size

            if len(opt.gpu_ids) > 0:
                torch.cuda.synchronize()

            optimize_start_time = time.time()

            model.set_input(data)

            model.optimize_parameters()

            if len(opt.gpu_ids) > 0:
                torch.cuda.synchronize()

            optimize_time = (
                (time.time() - optimize_start_time)
                / batch_size * 0.005
                + 0.995 * optimize_time
            )

            # -------------------------------------------------
            # Display images
            # -------------------------------------------------

            if total_iters % opt.display_freq == 0:

                save_result = (
                    total_iters % opt.update_html_freq == 0
                )

                model.compute_visuals()

                visualizer.display_current_results(
                    model.get_current_visuals(),
                    epoch,
                    save_result
                )

            # -------------------------------------------------
            # Print losses
            # -------------------------------------------------

            if total_iters % opt.print_freq == 0:

                losses = model.get_current_losses()

                visualizer.print_current_losses(
                    epoch,
                    epoch_iter,
                    losses,
                    optimize_time,
                    t_data
                )

                if opt.display_id is None or opt.display_id > 0:

                    visualizer.plot_current_losses(
                        epoch,
                        float(epoch_iter) / dataset_size,
                        losses
                    )

            # -------------------------------------------------
            # Periodic network checkpoint
            # -------------------------------------------------

            if total_iters % opt.save_latest_freq == 0:

                print(
                    'saving the latest model '
                    '(epoch %d, total_iters %d)'
                    % (epoch, total_iters)
                )

                print(opt.name)

                save_suffix = (
                    'iter_%d' % total_iters
                    if opt.save_by_iter
                    else 'latest'
                )

                model.save_networks(save_suffix)

            iter_data_time = time.time()

        # -----------------------------------------------------
        # 5. Save network checkpoints at epoch boundary
        # -----------------------------------------------------

        if epoch % opt.save_epoch_freq == 0:

            print(
                'saving the model at the end of epoch %d, iters %d'
                % (epoch, total_iters)
            )

            model.save_networks('latest')
            model.save_networks(epoch)

        # -----------------------------------------------------
        # 6. Update learning rate
        # -----------------------------------------------------

        model.update_learning_rate()

        # -----------------------------------------------------
        # 7. Save full training state
        # -----------------------------------------------------

        if epoch % opt.save_epoch_freq == 0:

            state_path = os.path.join(
                opt.checkpoints_dir,
                opt.name,
                'training_state_latest.pth'
            )

            model.save_training_state(
                state_path,
                epoch + 1,
                total_iters
            )

            # Preserve an epoch-specific checkpoint too.
            epoch_state_path = os.path.join(
                opt.checkpoints_dir,
                opt.name,
                'training_state_%d.pth' % epoch
            )

            model.save_training_state(
                epoch_state_path,
                epoch + 1,
                total_iters
            )

        # -----------------------------------------------------
        # 8. Epoch completion
        # -----------------------------------------------------

        print(
            'End of epoch %d / %d \t Time Taken: %d sec'
            % (
                epoch,
                final_epoch,
                time.time() - epoch_start_time
            )
        )

    print('Training completed.')
