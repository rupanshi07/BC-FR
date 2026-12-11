
import os
import torch

from options.train_options import TrainOptions
from data import create_dataset
from models import create_model


def main():
    opt = TrainOptions().parse()

    dataset = create_dataset(opt)
    dataset.set_epoch(opt.epoch_count)

    model = create_model(opt)

    first_data = next(iter(dataset))

    print("\nInitialising model...")
    model.data_dependent_initialize(first_data)

    print("\nCreating schedulers...")
    model.setup(opt)
    model.parallelize()

    # Perform one real optimization step to populate Adam states.
    print("\n========== OPTIMIZATION TEST ==========")

    model.set_input(first_data)
    model.optimize_parameters()

    original_optimizer_state_counts = [
        len(optimizer.state)
        for optimizer in model.optimizers
    ]

    print(
        "Optimizer state counts:",
        original_optimizer_state_counts
    )

    assert all(
        count > 0 for count in original_optimizer_state_counts
    ), "Some optimizer states are empty."

    # Record scheduler positions.
    original_scheduler_epochs = [
        scheduler.last_epoch
        for scheduler in model.schedulers
    ]

    print(
        "Scheduler epochs:",
        original_scheduler_epochs
    )

    # Set known adaptive CLIP values for checkpoint testing.
    model.clip_ema_A = 0.37
    model.clip_ema_B = 0.82
    model.clip_weight_A = 1.25
    model.clip_weight_B = 0.75
    # Save the original generator parameter.
    original_parameter = (
        next(model.netG_A.parameters())
        .detach().cpu().clone()
    )

    # Use a separate temporary checkpoint directory.
    checkpoint_path = (
        r"D:\torch_cache\bcfr_resume_test\training_state_test.pth"
    )

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    print("\n========== SAVE TEST ==========")

    model.save_training_state(
        checkpoint_path,
        next_epoch=2,
        total_iters=1234
    )

    if not os.path.isfile(checkpoint_path):
        raise RuntimeError("Checkpoint file was not created.")

    print("Checkpoint exists:", os.path.isfile(checkpoint_path))

    # Deliberately modify one generator parameter.
    with torch.no_grad():
        next(model.netG_A.parameters()).add_(1.0)

    print("\nGenerator parameter deliberately modified.")

    # Deliberately clear optimizer states.
    for optimizer in model.optimizers:
        optimizer.state.clear()

    print("Optimizer states deliberately cleared.")

    # Deliberately modify scheduler positions.
    for scheduler in model.schedulers:
        scheduler.last_epoch = -100

    print("Scheduler positions deliberately modified.")
    # Deliberately modify adaptive CLIP state.
    model.clip_ema_A = 9.0
    model.clip_ema_B = 9.0
    model.clip_weight_A = 9.0
    model.clip_weight_B = 9.0


    print("\n========== RESTORE TEST ==========")

    restored_epoch, restored_iters = (
        model.load_training_state(checkpoint_path)
    )

    # Verify adaptive CLIP state restoration.
    adaptive_state_restored = (
        model.clip_ema_A == 0.37
        and model.clip_ema_B == 0.82
        and model.clip_weight_A == 1.25
        and model.clip_weight_B == 0.75
    )

    print("Adaptive CLIP state restored:", adaptive_state_restored)
    # Verify generator parameter restoration.
    restored_parameter = (
        next(model.netG_A.parameters())
        .detach().cpu()
    )

    parameter_restored = torch.equal(
        original_parameter,
        restored_parameter
    )

    print("Generator parameter restored:", parameter_restored)

    # Verify optimizer-state restoration.
    restored_optimizer_state_counts = [
        len(optimizer.state)
        for optimizer in model.optimizers
    ]

    print(
        "Restored optimizer state counts:",
        restored_optimizer_state_counts
    )

    optimizer_states_restored = (
        restored_optimizer_state_counts
        == original_optimizer_state_counts
    )

    print(
        "Optimizer states restored:",
        optimizer_states_restored
    )

    # Verify scheduler-state restoration.
    restored_scheduler_epochs = [
        scheduler.last_epoch
        for scheduler in model.schedulers
    ]

    print(
        "Restored scheduler epochs:",
        restored_scheduler_epochs
    )

    scheduler_states_restored = (
        restored_scheduler_epochs
        == original_scheduler_epochs
    )

    print(
        "Scheduler states restored:",
        scheduler_states_restored
    )

    print("Restored next epoch:", restored_epoch)
    print("Restored total iterations:", restored_iters)

    print("\n========== FINAL CHECK ==========")

    assert adaptive_state_restored, (
        "Adaptive CLIP state was not restored."
    )
    assert parameter_restored, (
        "Generator parameter was not restored."
    )

    assert optimizer_states_restored, (
        "Optimizer states were not restored."
    )

    assert scheduler_states_restored, (
        "Scheduler states were not restored."
    )

    assert restored_epoch == 2, (
        "Incorrect epoch restored."
    )

    assert restored_iters == 1234, (
        "Incorrect iteration count restored."
    )

    print(
        "\nPASS: Full training-state save and restore test completed."
    )


if __name__ == '__main__':
    main()
