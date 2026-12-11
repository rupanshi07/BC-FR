import itertools
import torch
import torch.nn.functional as F

from .base_model import BaseModel
from . import networks
from .patchnce import PatchNCELoss
import util.util as util
from util.image_pool import ImagePool

from . import losses
import cv2
import numpy as np


class DCLModel(BaseModel):
    """DCLGAN model with optional CLIP semantic guidance."""

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Configure options specific to DCLGAN and the BC-FR extension."""
        parser.add_argument('--attn_layers', type=str, default='4, 7, 9',
                            help='compute spatial loss on which layers')
        parser.add_argument('--patch_nums', type=float, default=256,
                            help='select how many patches for shape consistency, -1 use all')
        parser.add_argument('--patch_size', type=int, default=64,
                            help='patch size to calculate the attention')
        parser.add_argument('--loss_mode', type=str, default='cos',
                            help='which loss type is used: cos | l1 | info')
        parser.add_argument('--use_norm', action='store_true',
                            help='normalize the feature map for FLSeSim')
        parser.add_argument('--learned_attn', action='store_true',
                            help='use the learnable attention map')
        parser.add_argument('--augment', action='store_true',
                            help='use data augmentation for contrastive learning')
        parser.add_argument('--T', type=float, default=0.07,
                            help='temperature for similarity')

        # Optional CLIP semantic guidance. A zero weight leaves the original
        # BC-FR objective unchanged and does not load CLIP.
        parser.add_argument('--lambda_clip', type=float, default=0.0,
                            help='weight for CLIP semantic guidance; 0 disables CLIP')
        parser.add_argument('--clip_model', type=str, default='ViT-B/32',
                            help='OpenAI CLIP architecture')
        parser.add_argument('--clip_prompt_A', type=str, default='a photo of a horse',
                            help='text prompt describing domain A')
        parser.add_argument('--clip_prompt_B', type=str, default='a photo of a zebra',
                            help='text prompt describing domain B')
        parser.add_argument('--adaptive_clip', action='store_true',
                            help='adapt the relative weights of the two directional CLIP losses')
        parser.add_argument('--clip_ema_decay', type=float, default=0.9,
                            help='EMA decay for adaptive directional CLIP weighting')

        parser.add_argument('--DCL_mode', type=str, default="DCL", choices=['DCL'])
        parser.add_argument('--lambda_GAN', type=float, default=1.0,
                            help='weight for GAN loss')
        parser.add_argument('--lambda_NCE', type=float, default=2.0,
                            help='weight for NCE loss')
        parser.add_argument('--lambda_IDT', type=float, default=1.0,
                            help='weight for identity loss')
        parser.add_argument('--nce_idt', type=util.str2bool, nargs='?', const=True, default=False,
                            help='use NCE loss for identity mapping')
        parser.add_argument('--nce_layers', type=str, default='4,8,12,16',
                            help='compute NCE loss on which layers')
        parser.add_argument('--nce_includes_all_negatives_from_minibatch',
                            type=util.str2bool, nargs='?', const=True, default=False,
                            help='include negatives from other minibatch samples')
        parser.add_argument('--netF', type=str, default='mlp_sample',
                            choices=['sample', 'reshape', 'mlp_sample'],
                            help='how to downsample the feature map')
        parser.add_argument('--netF_nc', type=int, default=256)
        parser.add_argument('--nce_T', type=float, default=0.07,
                            help='temperature for NCE loss')
        parser.add_argument('--num_patches', type=int, default=256,
                            help='number of patches per layer')
        parser.add_argument('--flip_equivariance', type=util.str2bool, nargs='?',
                            const=True, default=False,
                            help='Enforce flip-equivariance as additional regularization.')

        parser.set_defaults(pool_size=0)
        opt, _ = parser.parse_known_args()

        if opt.DCL_mode.lower() == "dcl":
            parser.set_defaults(nce_idt=True, lambda_NCE=2.0)
        else:
            raise ValueError(opt.DCL_mode)

        return parser

    def __init__(self, opt):
        BaseModel.__init__(self, opt)

        self.lambda_clip = float(getattr(opt, 'lambda_clip', 0.0))
        self.adaptive_clip = bool(getattr(opt, 'adaptive_clip', False))
        self.clip_ema_decay = float(getattr(opt, 'clip_ema_decay', 0.9))

        if self.lambda_clip < 0:
            raise ValueError('--lambda_clip must be >= 0')
        if not 0.0 <= self.clip_ema_decay < 1.0:
            raise ValueError('--clip_ema_decay must be in [0, 1)')
        if self.adaptive_clip and self.lambda_clip <= 0:
            raise ValueError('--adaptive_clip requires --lambda_clip > 0')

        # Running statistics used only when adaptive CLIP weighting is enabled.
        self.clip_ema_A = None
        self.clip_ema_B = None
        self.clip_weight_A = 1.0
        self.clip_weight_B = 1.0

        self.loss_names = ['D_A', 'G_A', 'NCE1', 'D_B', 'G_B', 'NCE2', 'G']
        if self.lambda_clip > 0 and self.isTrain:
            self.loss_names += ['CLIP_A', 'CLIP_B']

        visual_names_A = ['real_A', 'fake_B']
        visual_names_B = ['real_B', 'fake_A']
        self.nce_layers = [int(i) for i in self.opt.nce_layers.split(',')]

        if opt.nce_idt and self.isTrain:
            self.loss_names += ['idt_B', 'idt_A']
            visual_names_A.append('idt_B')
            visual_names_B.append('idt_A')

        self.visual_names = visual_names_A + visual_names_B

        if self.isTrain:
            self.model_names = ['G_A', 'F1', 'D_A', 'G_B', 'F2', 'D_B', 'A_A', 'A_B']
        else:
            self.model_names = ['G_A', 'G_B', 'A_A', 'A_B']

        self.netG_A = networks.define_G(
            opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.normG,
            not opt.no_dropout, opt.init_type, opt.init_gain, opt.no_antialias,
            opt.no_antialias_up, self.gpu_ids, opt
        )
        self.netG_B = networks.define_G(
            opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.normG,
            not opt.no_dropout, opt.init_type, opt.init_gain, opt.no_antialias,
            opt.no_antialias_up, self.gpu_ids, opt
        )
        self.netF1 = networks.define_F(
            opt.input_nc, opt.netF, opt.normG, not opt.no_dropout,
            opt.init_type, opt.init_gain, opt.no_antialias, self.gpu_ids, opt
        )
        self.netF2 = networks.define_F(
            opt.input_nc, opt.netF, opt.normG, not opt.no_dropout,
            opt.init_type, opt.init_gain, opt.no_antialias, self.gpu_ids, opt
        )

        self.netA_A = networks.define_A(
            opt.input_nc, 1, opt.ngf, opt.netA, opt.normG, not opt.no_dropout,
            opt.init_type, opt.init_gain, opt.no_antialias, opt.no_antialias_up,
            self.gpu_ids, opt
        )
        self.netA_B = networks.define_A(
            opt.input_nc, 1, opt.ngf, opt.netA, opt.normG, not opt.no_dropout,
            opt.init_type, opt.init_gain, opt.no_antialias, opt.no_antialias_up,
            self.gpu_ids, opt
        )

        # CLIP is deliberately not part of model_names or optimizers:
        # its parameters remain frozen and are not trained/checkpointed.
        self.clip_model = None
        self.clip_text_A = None
        self.clip_text_B = None
        if self.lambda_clip > 0:
            self._initialize_clip(opt)

        if self.isTrain:
            self.netD_A = networks.define_D(
                opt.output_nc, opt.ndf, opt.netD, opt.n_layers_D, opt.normD,
                opt.init_type, opt.init_gain, opt.no_antialias, self.gpu_ids, opt
            )
            self.netD_B = networks.define_D(
                opt.output_nc, opt.ndf, opt.netD, opt.n_layers_D, opt.normD,
                opt.init_type, opt.init_gain, opt.no_antialias, self.gpu_ids, opt
            )
            self.fake_A_pool = ImagePool(opt.pool_size)
            self.fake_B_pool = ImagePool(opt.pool_size)

            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionNCE = [
                PatchNCELoss(opt).to(self.device) for _ in self.nce_layers
            ]

            self.attn_layers = [int(i) for i in self.opt.attn_layers.split(',')]
            self.normalization = losses.Normalization(self.device)
            self.netPre = losses.VGG16().to(self.device)
            self.netPre2 = losses.VGG16().to(self.device)
            self.criterionSpatial = losses.SpatialCorrelativeLoss(
                opt.loss_mode, opt.patch_nums, opt.patch_size, opt.use_norm,
                opt.learned_attn, gpu_ids=self.gpu_ids, T=opt.T
            ).to(self.device)
            self.criterionSpatial2 = losses.SpatialCorrelativeLoss(
                opt.loss_mode, opt.patch_nums, opt.patch_size, opt.use_norm,
                opt.learned_attn, gpu_ids=self.gpu_ids, T=opt.T
            ).to(self.device)
            self.criterionStyle = losses.StyleLoss().to(self.device)
            self.criterionStyle2 = losses.StyleLoss().to(self.device)
            self.set_requires_grad([self.netPre], False)
            self.set_requires_grad([self.netPre2], False)

            self.criterioncc1 = torch.nn.L1Loss().to(self.device)
            self.criterioncc2 = torch.nn.L1Loss().to(self.device)
            self.criterionIdt = torch.nn.L1Loss().to(self.device)
            self.criterionSim = torch.nn.L1Loss(reduction='sum').to(self.device)

            self.optimizer_A = torch.optim.Adam(
                itertools.chain(self.netA_A.parameters(), self.netA_B.parameters()),
                lr=opt.lr, betas=(opt.beta1, opt.beta2)
            )
            self.optimizer_G = torch.optim.Adam(
                itertools.chain(self.netG_A.parameters(), self.netG_B.parameters()),
                lr=opt.lr, betas=(opt.beta1, opt.beta2)
            )
            self.optimizer_D = torch.optim.Adam(
                itertools.chain(self.netD_A.parameters(), self.netD_B.parameters()),
                lr=opt.lr, betas=(opt.beta1, opt.beta2)
            )
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)
            self.optimizers.append(self.optimizer_A)

    def _initialize_clip(self, opt):
        """Load frozen CLIP and cache the two domain text embeddings."""
        try:
            import clip
        except ImportError as exc:
            raise ImportError(
                "CLIP guidance was enabled, but the 'clip' package is not installed. "
                "Install OpenAI CLIP or set --lambda_clip 0."
            ) from exc

        clip_name = getattr(opt, 'clip_model', 'ViT-B/32')
        self.clip_model, _ = clip.load(clip_name, device=self.device, jit=False)
        self.clip_model.eval()
        self.clip_model.requires_grad_(False)

        prompt_A = getattr(opt, 'clip_prompt_A', 'a photo of a horse')
        prompt_B = getattr(opt, 'clip_prompt_B', 'a photo of a zebra')
        tokens_A = clip.tokenize([prompt_A]).to(self.device)
        tokens_B = clip.tokenize([prompt_B]).to(self.device)

        with torch.no_grad():
            self.clip_text_A = self.clip_model.encode_text(tokens_A).float()
            self.clip_text_B = self.clip_model.encode_text(tokens_B).float()
            self.clip_text_A = F.normalize(self.clip_text_A, dim=-1)
            self.clip_text_B = F.normalize(self.clip_text_B, dim=-1)

        self.clip_mean = torch.tensor(
            [0.48145466, 0.4578275, 0.40821073],
            device=self.device
        ).view(1, 3, 1, 1)
        self.clip_std = torch.tensor(
            [0.26862954, 0.26130258, 0.27577711],
            device=self.device
        ).view(1, 3, 1, 1)

    def _clip_image_embedding(self, generated_images):
        """
        Convert generated images from [-1, 1] to CLIP input format.
        All image operations remain in PyTorch so gradients reach the generator.
        """
        images = (generated_images + 1.0) / 2.0
        images = images.clamp(0.0, 1.0)
        images = F.interpolate(
            images, size=(224, 224), mode='bicubic',
            align_corners=False, antialias=True
        )
        images = (images - self.clip_mean) / self.clip_std
        image_features = self.clip_model.encode_image(images)
        image_features = image_features.float()
        return F.normalize(image_features, dim=-1)

    def _clip_directional_loss(self, generated_images, text_features):
        image_features = self._clip_image_embedding(generated_images)
        text_features = text_features.to(dtype=image_features.dtype)
        similarity = (image_features * text_features).sum(dim=-1)
        return (1.0 - similarity).mean()

    def _update_adaptive_clip_weights(self):
        """
        Inverse-EMA magnitude balancing with bounded weights.
        Final weights remain in [0.5, 1.5] with mean exactly 1.
        """
        value_A = float(self.loss_CLIP_A.detach().mean().item())
        value_B = float(self.loss_CLIP_B.detach().mean().item())

        if self.clip_ema_A is None:
            self.clip_ema_A = max(value_A, 1e-8)
            self.clip_ema_B = max(value_B, 1e-8)
        else:
            d = self.clip_ema_decay
            self.clip_ema_A = d * self.clip_ema_A + (1.0 - d) * max(value_A, 1e-8)
            self.clip_ema_B = d * self.clip_ema_B + (1.0 - d) * max(value_B, 1e-8)

        mean_ema = 0.5 * (self.clip_ema_A + self.clip_ema_B)
        weight_A = mean_ema / max(self.clip_ema_A, 1e-8)

        # Keep both weights in [0.5, 1.5] and enforce mean 1.
        # For two directions, weight_B = 2 - weight_A.
        weight_A = min(max(weight_A, 0.5), 1.5)

        self.clip_weight_A = weight_A
        self.clip_weight_B = 2.0 - weight_A

    # --------------------------------------------------
    # Adaptive CLIP checkpoint state
    # --------------------------------------------------

    def get_extra_training_state(self):
        return {
            'clip_ema_A': self.clip_ema_A,
            'clip_ema_B': self.clip_ema_B,
            'clip_weight_A': self.clip_weight_A,
            'clip_weight_B': self.clip_weight_B,
        }

    def load_extra_training_state(self, state):
        if state is None:
            print(
                'No adaptive CLIP state in checkpoint; '
                'using initial values.'
            )
            return

        self.clip_ema_A = state.get('clip_ema_A')
        self.clip_ema_B = state.get('clip_ema_B')
        self.clip_weight_A = float(
            state.get('clip_weight_A', 1.0)
        )
        self.clip_weight_B = float(
            state.get('clip_weight_B', 1.0)
        )

        print('Adaptive CLIP state restored.')

    def data_dependent_initialize(self, data):
        """
        Initialize feature MLPs from a first forward pass, then initialize
        their optimizer. This follows the original DCL training sequence.
        """
        self.set_input(data)
        bs_per_gpu = self.real_A.size(0) // max(len(self.opt.gpu_ids), 1)
        self.real_A = self.real_A[:bs_per_gpu]
        self.real_B = self.real_B[:bs_per_gpu]
        self.forward()

        if self.opt.isTrain:
            self.compute_G_loss().backward()
            self.backward_D_A()
            self.backward_D_B()
            self.optimizer_F = torch.optim.Adam(
                itertools.chain(self.netF1.parameters(), self.netF2.parameters())
            )
            self.optimizers.append(self.optimizer_F)

    def optimize_parameters(self):
        self.forward()

        # Update discriminators.
        self.set_requires_grad([self.netD_A, self.netD_B], True)
        self.optimizer_D.zero_grad()
        self.backward_D_A()
        self.backward_D_B()
        self.optimizer_D.step()

        # Update generators, attention networks and feature MLPs.
        self.set_requires_grad([self.netD_A, self.netD_B], False)
        self.optimizer_G.zero_grad()
        self.optimizer_A.zero_grad()

        if self.opt.netF == 'mlp_sample':
            self.optimizer_F.zero_grad()

        self.loss_G = self.compute_G_loss()
        self.loss_G.backward()

        self.optimizer_G.step()
        self.optimizer_A.step()

        if self.opt.netF == 'mlp_sample':
            self.optimizer_F.step()

    def set_input(self, input):
        """Load a paired batch, respecting the configured translation direction."""
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

    def mask_layer(self, foreground, background, mask):
        mask = (mask + 1.0) / 2.0
        return foreground * mask + background * (1.0 - mask)

    def forward(self):
        """Generate both translation directions and attention reconstructions."""
        self.fake_B = self.netG_A(self.real_A)
        self.fake_A = self.netG_B(self.real_B)

        if self.opt.nce_idt:
            self.idt_A = self.netG_A(self.real_B)
            self.idt_B = self.netG_B(self.real_A)
            self.idB = self.idt_A
            self.idA = self.idt_B

        self.attn_real_A = self.netA_A(self.real_A)
        self.merge_rec_A = self.mask_layer(self.real_A, self.fake_B, self.attn_real_A)
        self.attn_real_B = self.netA_B(self.real_B)
        self.merge_rec_B = self.mask_layer(self.real_B, self.fake_A, self.attn_real_B)

    def backward_D_basic(self, netD, real, fake):
        """Calculate and backpropagate one discriminator's loss."""
        pred_real = netD(real)
        loss_D_real = self.criterionGAN(pred_real, True)
        pred_fake = netD(fake.detach())
        loss_D_fake = self.criterionGAN(pred_fake, False)
        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        return loss_D

    def backward_D_A(self):
        fake_B = self.fake_B_pool.query(self.fake_B)
        self.loss_D_A = self.backward_D_basic(
            self.netD_A, self.real_B, fake_B
        ) * self.opt.lambda_GAN

    def backward_D_B(self):
        fake_A = self.fake_A_pool.query(self.fake_A)
        self.loss_D_B = self.backward_D_basic(
            self.netD_B, self.real_A, fake_A
        ) * self.opt.lambda_GAN

    def compute_G_loss(self):
        """Compute the original BC-FR objective plus optional CLIP guidance."""
        fakeB = self.fake_B
        fakeA = self.fake_A

        if self.opt.lambda_GAN > 0.0:
            pred_fakeB = self.netD_A(fakeB)
            pred_fakeA = self.netD_B(fakeA)
            self.loss_G_A = self.criterionGAN(
                pred_fakeB, True
            ).mean() * self.opt.lambda_GAN
            self.loss_G_B = self.criterionGAN(
                pred_fakeA, True
            ).mean() * self.opt.lambda_GAN
        else:
            self.loss_G_A = 0.0
            self.loss_G_B = 0.0

        if self.opt.lambda_NCE > 0.0:
            self.loss_NCE1 = self.calculate_NCE_loss1(
                self.real_A, self.fake_B
            ) * self.opt.lambda_NCE
            self.loss_NCE2 = self.calculate_NCE_loss2(
                self.real_B, self.fake_A
            ) * self.opt.lambda_NCE
            self.loss_NCE1_2 = self.calculate_NCE_loss1(
                self.fake_A, self.real_B
            ) * self.opt.lambda_NCE
            self.loss_NCE2_2 = self.calculate_NCE_loss2(
                self.fake_B, self.real_A
            ) * self.opt.lambda_NCE
        else:
            self.loss_NCE1 = 0.0
            self.loss_NCE2 = 0.0
            self.loss_NCE1_2 = 0.0
            self.loss_NCE2_2 = 0.0

        if self.opt.lambda_NCE > 0.0 and self.opt.nce_idt:
            self.loss_idt_A = self.criterionIdt(
                self.idt_A, self.real_B
            ) * self.opt.lambda_IDT
            self.loss_idt_B = self.criterionIdt(
                self.idt_B, self.real_A
            ) * self.opt.lambda_IDT
            loss_NCE_both = (
                (self.loss_NCE1 + self.loss_NCE2) * 0.25
                + (self.loss_idt_A + self.loss_idt_B) * 0.5
            )
        else:
            loss_NCE_both = (self.loss_NCE1 + self.loss_NCE2) * 0.5

        self.loss_cycle_A = self.criterioncc1(self.merge_rec_A, self.real_A)
        self.loss_cycle_B = self.criterioncc2(self.merge_rec_B, self.real_B)

        # Directional CLIP constraints:
        # G_A(A) = fake_B should match domain-B text; G_B(B) = fake_A
        # should match domain-A text.
        if self.lambda_clip > 0 and self.isTrain:
            self.loss_CLIP_A = self._clip_directional_loss(
                self.fake_A, self.clip_text_A
            )
            self.loss_CLIP_B = self._clip_directional_loss(
                self.fake_B, self.clip_text_B
            )

            if self.adaptive_clip:
                self._update_adaptive_clip_weights()
            else:
                self.clip_weight_A = 1.0
                self.clip_weight_B = 1.0

            clip_loss = self.lambda_clip * (
                self.clip_weight_A * self.loss_CLIP_A
                + self.clip_weight_B * self.loss_CLIP_B
            )
        else:
            self.loss_CLIP_A = 0.0
            self.loss_CLIP_B = 0.0
            clip_loss = 0.0

        # Original BC-FR loss, retained as-is, with CLIP added as a separate term.
        self.loss_G = (
            (self.loss_G_A + self.loss_G_B) * 0.5
            + loss_NCE_both
            + 0.25 * (self.loss_NCE1_2 + self.loss_NCE2_2)
            + 0.1 * (self.loss_cycle_A + self.loss_cycle_B)
            + clip_loss
        )
        return self.loss_G

    def calculate_NCE_loss1(self, src, tgt):
        n_layers = len(self.nce_layers)
        feat_q = self.netG_B(tgt, self.nce_layers, encode_only=True)
        feat_k = self.netG_A(src, self.nce_layers, encode_only=True)
        feat_k_pool, sample_ids = self.netF1(
            feat_k, self.opt.num_patches, None
        )
        feat_q_pool, _ = self.netF2(
            feat_q, self.opt.num_patches, sample_ids
        )
        total_nce_loss = 0.0
        for f_q, f_k, crit, _ in zip(
            feat_q_pool, feat_k_pool, self.criterionNCE, self.nce_layers
        ):
            total_nce_loss += crit(f_q, f_k).mean()
        return total_nce_loss / n_layers

    def calculate_NCE_loss2(self, src, tgt):
        n_layers = len(self.nce_layers)
        feat_q = self.netG_A(tgt, self.nce_layers, encode_only=True)
        feat_k = self.netG_B(src, self.nce_layers, encode_only=True)
        feat_k_pool, sample_ids = self.netF2(
            feat_k, self.opt.num_patches, None
        )
        feat_q_pool, _ = self.netF1(
            feat_q, self.opt.num_patches, sample_ids
        )
        total_nce_loss = 0.0
        for f_q, f_k, crit, _ in zip(
            feat_q_pool, feat_k_pool, self.criterionNCE, self.nce_layers
        ):
            total_nce_loss += crit(f_q, f_k).mean()
        return total_nce_loss / n_layers

    def generate_visuals_for_evaluation(self, data, mode):
        with torch.no_grad():
            visuals = {}
            AtoB = self.opt.direction == "AtoB"
            G = self.netG_A
            source = data["A" if AtoB else "B"].to(self.device)
            if mode == "forward":
                visuals["fake_B"] = G(source)
            else:
                raise ValueError("mode %s is not recognized" % mode)
            return visuals

    def calculate_NCE_lossid1(self, src, tgt):
        n_layers = len(self.nce_layers)
        feat_q = self.netG_B(tgt, self.nce_layers, encode_only=True)
        feat_k = self.netG_A(src, self.nce_layers, encode_only=True)
        feat_k_pool, sample_ids = self.netF2(
            feat_k, self.opt.num_patches, None
        )
        feat_q_pool, _ = self.netF2(
            feat_q, self.opt.num_patches, sample_ids
        )
        total_nce_loss = 0.0
        for f_q, f_k, crit, _ in zip(
            feat_q_pool, feat_k_pool, self.criterionNCE, self.nce_layers
        ):
            total_nce_loss += crit(f_q, f_k).mean()
        return total_nce_loss / n_layers

    def calculate_NCE_lossid2(self, src, tgt):
        n_layers = len(self.nce_layers)
        feat_q = self.netG_A(tgt, self.nce_layers, encode_only=True)
        feat_k = self.netG_B(src, self.nce_layers, encode_only=True)
        feat_k_pool, sample_ids = self.netF1(
            feat_k, self.opt.num_patches, None
        )
        feat_q_pool, _ = self.netF1(
            feat_q, self.opt.num_patches, sample_ids
        )
        total_nce_loss = 0.0
        for f_q, f_k, crit, _ in zip(
            feat_q_pool, feat_k_pool, self.criterionNCE, self.nce_layers
        ):
            total_nce_loss += crit(f_q, f_k).mean()
        return total_nce_loss / n_layers

    def Spatial_Loss(self, net, src, tgt, other=None):
        """Calculate spatial similarity and dissimilarity loss."""
        n_layers = len(self.attn_layers)
        feats_src = net(src, self.attn_layers, encode_only=True)
        feats_tgt = net(tgt, self.attn_layers, encode_only=True)
        if other is not None:
            feats_oth = net(torch.flip(other, [2, 3]), self.attn_layers,
                            encode_only=True)
        else:
            feats_oth = [None for _ in range(n_layers)]

        total_loss = 0.0
        for i, (feat_src, feat_tgt, feat_oth) in enumerate(
            zip(feats_src, feats_tgt, feats_oth)
        ):
            total_loss += self.criterionSpatial.loss(
                feat_src, feat_tgt, feat_oth, i
            ).mean()

        if not self.criterionSpatial.conv_init:
            self.criterionSpatial.update_init_()
        return total_loss / n_layers

    def Spatial_Loss2(self, net, src, tgt, other=None):
        """Calculate spatial similarity and dissimilarity loss."""
        n_layers = len(self.attn_layers)
        feats_src = net(src, self.attn_layers, encode_only=True)
        feats_tgt = net(tgt, self.attn_layers, encode_only=True)
        if other is not None:
            feats_oth = net(torch.flip(other, [2, 3]), self.attn_layers,
                            encode_only=True)
        else:
            feats_oth = [None for _ in range(n_layers)]

        total_loss = 0.0
        for i, (feat_src, feat_tgt, feat_oth) in enumerate(
            zip(feats_src, feats_tgt, feats_oth)
        ):
            total_loss += self.criterionSpatial2.loss(
                feat_src, feat_tgt, feat_oth, i
            ).mean()

        if not self.criterionSpatial2.conv_init:
            self.criterionSpatial2.update_init_()
        return total_loss / n_layers
