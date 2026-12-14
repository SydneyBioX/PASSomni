import sys
import math
import einops
import collections
from collections import OrderedDict

import torch
import torchmetrics
import pytorch_lightning as pl
import torch.nn as nn
import torch.nn.functional as F


def get_model(algorithm_name, algorithm_args):
    allowed_models = ['TransformerEncoderNetwork',
                      'DownstreamMLP', 'MLP', 'DeepConvLSTM',
                      'LSTMNetwork', 'CNN']
    if algorithm_name in allowed_models:
        cls = getattr(sys.modules[__name__], algorithm_name)
        return cls(algorithm_args)
    else:
        raise ValueError((f'No algorithm with name "{algorithm_name}".\n'
                          f'Allowed algorithms: {allowed_models}'))

def get_model_class(algorithm_name):
    '''Returns the class without creating an object'''
    allowed_models = ['TransformerEncoderNetwork',
                      'DownstreamMLP', 'MLP', 'DeepConvLSTM',
                      'LSTMNetwork', 'CNN']
    if algorithm_name in allowed_models:
        cls = getattr(sys.modules[__name__], algorithm_name)
        return cls
    else:
        raise ValueError((f'No algorithm with name "{algorithm_name}".\n'
                          f'Allowed algorithms: {allowed_models}'))


###########################################################################
#                 Def DL models for the framework                         #
###########################################################################


class TransformerEncoderNetwork(pl.LightningModule):
    def __init__(self, args):
        '''TransformerEncoder network

        Consisting of input embedding (linear projection),
        positional encoding, transformer encoder layers,
        and final prediction head (MLP)

        '''
        super().__init__()
        # Architecture
        self.emb = InputEmbeddingPosEncoding(args)
        encoder_layer = TransformerEncoderLayer(
            d_model=args['d_model'],
            nhead=args['nhead'],
            dim_feedforward=args['dim_feedforward'],
            dropout=args['dropout'],
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=args['n_encoder_layers']
        )
        self.seq_operation = args['seq_operation'] \
                if 'seq_operation' in args else None
        self.prediction_head = get_pred_head(
            num_layers=args['n_prediction_head_layers'],
            input_dim=args['d_model'],
            output_dim=args['output_dim'],
            hidden_dim=args['dim_prediction_head']
        )
        self.automatic_optimization = False
        self.algorithm_args = args
        self.criterion = get_loss(args['loss'])
        self.output_activation = get_activation(args['output_activation'])
        self.metrics = init_metrics(args['metrics'], args)
        self.val_metrics = init_metrics(args['metrics'], args)
        self.test_metrics = init_metrics(args['metrics'], args)
        self.save_hyperparameters()

    def forward(self, x, output_attention=False):
        x = self.emb(x)
        x = self.transformer_encoder(
            x,
            output_attention=output_attention
        )
        if output_attention:
            x, attention_weights = x
        x = apply_seq_operation(x, self.seq_operation)
        x = self.prediction_head(x)
        y_hat = self.output_activation(x, dim=-1)
        if output_attention:
            return y_hat, attention_weights
        else:
            return y_hat

    def training_step(self, train_batch, batch_idx):
        opt = self.optimizers()
        x, y = train_batch
        x = self.emb(x)
        x = self.transformer_encoder(x)
        x = apply_seq_operation(x, self.seq_operation)
        y_hat = self.prediction_head(x)
        loss = self.criterion(y_hat, y)
        ##### Optimization #####
        opt.zero_grad()
        self.manual_backward(loss)
        sch = self.lr_schedulers()
        opt.step()
        if sch is not None: sch.step()
        ##### Logging #####
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict({'lr': opt.param_groups[0]['lr']}, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True)
        self._log_metrics(y, y_hat, self.metrics, step_call='train')

    def validation_step(self, val_batch, batch_idx):
        x, y = val_batch
        x = self.emb(x)
        x = self.transformer_encoder(x)
        x = apply_seq_operation(x, self.seq_operation)
        y_hat = self.prediction_head(x)
        loss = self.criterion(y_hat, y)
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self._log_metrics(y, y_hat, self.val_metrics, step_call='val')

    def test_step(self, test_batch, batch_idx):
        x, y = test_batch
        x = self.emb(x)
        x = self.transformer_encoder(x)
        x = apply_seq_operation(x, self.seq_operation)
        y_hat = self.prediction_head(x)
        loss = self.criterion(y_hat, y)
        self.log('test_loss', loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self._log_metrics(y, y_hat, self.test_metrics, step_call='test')

    def _log_metrics(self, y, y_hat, metrics_list, step_call):
        for metric in metrics_list:
            if type(metric) == torchmetrics.KLDivergence:
                # Compute softmax for pred to get probs
                y_hat_prob = self.output_activation(y_hat, dim=1)
                # Stack batches and sequences for KLD
                metric(einops.rearrange(y, 'N S C -> (N S) C'),
                       einops.rearrange(y_hat_prob, 'N S C -> (N S) C'))
            else:
                metric(einops.rearrange(y_hat, 'N S C -> N C S'), y)
            self.log(
                step_call+'_'+str(metric),
                metric,
                prog_bar=False,
                on_step=False,
                on_epoch=True
            )

    def configure_optimizers(self):
        return config_optimizers(self.algorithm_args, self.parameters)


class DownstreamMLP(pl.LightningModule):
    def __init__(self, args):
        """MLP with given upstream model."""
        super().__init__()

        args = dict(args)

        inference_from_checkpoint = args.get(
            "inference_from_checkpoint",
            False,
        )

        # During training:
        #   read upstream architecture args from upstream_model_path
        #   and save them into the downstream checkpoint.
        #
        # During inference:
        #   upstream_model_path may be None, so upstream_args must already exist.
        if not inference_from_checkpoint:
            args = attach_upstream_args_from_ckpt(args)

        rw = args["random_weight_init"] if "random_weight_init" in args else False

        if inference_from_checkpoint:
            rw = True    


        # ===== Input / channel settings =====
        # New input shape: [B, T, F, C]
        
        self.n_channel = args['n_channel']
        self.upstream_branches = self.n_channel
        self.weight_sharing = args['weight_sharing'] \
            if 'weight_sharing' in args else False

        # ===== Upstream models =====
        self.upstream_models = torch.nn.ModuleList()

        _actual_upstream_branches = 1 if self.weight_sharing else self.upstream_branches

        rmv_GPE = args['rmv_GPE'] if 'rmv_GPE' in args else False

        upstream_model_path = args.get("upstream_model_path", None)

        if inference_from_checkpoint:
            upstream_model_path = None

        for _ in range(_actual_upstream_branches):
            self.upstream_models.extend([UpstreamModel(
                    algorithm_name=args["upstream_algorithm"],
                    model_path=upstream_model_path,
                    cut_layers=args["rmv_upstream_layers"],
                    weighted_sum_layer=args["weighted_sum_layer"],
                    random_weight_init=rw,
                    rmv_GPE=rmv_GPE,
                    upstream_args=args.get("upstream_args", None),
                    inference_from_checkpoint=inference_from_checkpoint,
                )])


        self.has_unfroze = False
        for um in self.upstream_models:
            um.freeze()

        # ===== Fine-tuning control =====
        self.fine_tune_step = args.get('fine_tune_step', 1.0)
        self.total_step_count = args.get('total_step_count', 1)
        assert 0 <= self.fine_tune_step <= 1

        # ===== Get upstream output dim =====
        ph_dim = self._get_upstream_output_dim(
            input_dim=args['input_dim'],
            sequence_length=args['sequence_length']
        )
        self.ph_dim = ph_dim

        # ===== Weighted channel fusion =====
        self.channel_fusion_type = args.get('channel_fusion_type', 'c')
        self.channel_fusion_hidden_dim = args.get('channel_fusion_hidden_dim', 64)

        self.channel_fusion = ChannelFusion(
            n_channel=self.n_channel,
            d_model=ph_dim,
            fusion_type=self.channel_fusion_type,
            hidden_dim=self.channel_fusion_hidden_dim
        )

        # ===== Prediction head =====
        self.prediction_head = get_pred_head(
            num_layers=args['n_prediction_head_layers'],
            input_dim=ph_dim,
            hidden_dim=args['dim_prediction_head'],
            output_dim=args['output_dim']
        )

        self.automatic_optimization = False
        self.algorithm_args = args
        self.output_activation = get_activation(args["output_activation"])
        if inference_from_checkpoint:
            self.criterion = None
            self.metrics = torch.nn.ModuleList()
            self.val_metrics = torch.nn.ModuleList()
        else:
            self.criterion = build_loss(args)
            self.metrics = init_metrics(args["metrics"], args)
            self.val_metrics = init_metrics(args["metrics"], args)

        # save the updated args, including upstream_args, into downstream checkpoint.
        self.save_hyperparameters({"args": args})

        self.n_steps = 0

    def forward(self, x):
        """
        x:
            Tensor [B, T, F, C]
            or
            list [x, x_ts], where x is [B, T, F, C]

        returns:
            y_hat
        """
        x = self.upstream_feature_extraction(x)   # [B, T, D, C]
        x = self.fuse_channels(x)                 # [B, T, D]
        x = self.prediction_head(x)
        y_hat = self.output_activation(x, dim=-1)
        return y_hat

    def upstream_feature_extraction(self, x):
        """
        Input:
            x: [B, T, F, C]
        Output:
            [B, T, D, C]
        """
        channel_features = []

        if type(x) != list:
            assert x.dim() == 4, \
                f"Expected input shape [B, T, F, C], got {x.shape}"
            assert x.shape[-1] == self.upstream_branches, \
                f"Input channel number {x.shape[-1]} != n_channel {self.upstream_branches}"

            for idx in range(self.upstream_branches):
                upstream_model = self.upstream_models[0] \
                    if self.weight_sharing else self.upstream_models[idx]

                x_channel = x[:, :, :, idx]       # [B, T, F]
                feat = upstream_model(x_channel)  # [B, T, D]

                assert feat.dim() == 3, \
                    f"Expected upstream output [B, T, D], got {feat.shape}"
                channel_features.append(feat)

        else:
            x, x_ts = x
            assert x.dim() == 4, \
                f"Expected input shape [B, T, F, C], got {x.shape}"
            assert x.shape[-1] == self.upstream_branches, \
                f"Input channel number {x.shape[-1]} != n_channel {self.upstream_branches}"

            for idx in range(self.upstream_branches):
                upstream_model = self.upstream_models[0] \
                    if self.weight_sharing else self.upstream_models[idx]

                x_channel = x[:, :, :, idx]               # [B, T, F]
                feat = upstream_model([x_channel, x_ts])  # [B, T, D]

                assert feat.dim() == 3, \
                    f"Expected upstream output [B, T, D], got {feat.shape}"
                channel_features.append(feat)

        x = torch.stack(channel_features, dim=-1)         # [B, T, D, C]
        return x

    def fuse_channels(self, x, return_weights=False):
        """
        Input:
            x: [B, T, D, C]
        Output:
            [B, T, D]
        """
        assert x.dim() == 4, f"Expected [B, T, D, C], got {x.shape}"
        assert x.shape[-1] == self.n_channel, \
            f"Expected last dim == n_channel ({self.n_channel}), got {x.shape[-1]}"

        return self.channel_fusion(x, return_weights=return_weights)

    def fused_lasso_penalty(self, y_hat, mask=None):
        """
        Temporal fused lasso penalty over frame-level logits.

        y_hat: [B, T, C], raw logits before output activation
        mask:  [B, T], 1 for valid frames, 0 for padded frames

        penalty = mean_t ||logit_t - logit_{t-1}||_1
        """
        if y_hat.ndim != 3:
            return y_hat.new_tensor(0.0)

        z = y_hat

        # [B, T-1, C] -> [B, T-1]
        diff = torch.abs(z[:, 1:, :] - z[:, :-1, :]).sum(dim=-1)

        if mask is not None:
            valid = (mask[:, 1:] > 0) & (mask[:, :-1] > 0)
            diff = diff[valid]
        else:
            diff = diff.reshape(-1)

        if diff.numel() == 0:
            return y_hat.new_tensor(0.0)

        return diff.mean()
    
    def training_step(self, train_batch, batch_idx):
        self.n_steps += 1
        progress = self.n_steps / self.total_step_count

        if (not self.has_unfroze) and progress > self.fine_tune_step:
            print("Unfreeze upstream_model")

            for um in self.upstream_models:
                um.unfreeze()

            opt = self.optimizers()

            for param_group in opt.param_groups:
                group_name = param_group.get("name", "")
                old_lr = param_group["lr"]

                if group_name == "upstream":
                    param_group["lr"] = float(
                        self.algorithm_args.get("upstream_lr", 1e-5)
                    )
                elif group_name == "head":
                    param_group["lr"] = old_lr

                print(
                    f"LR after unfreeze [{group_name}]: "
                    f"{old_lr:.2e} -> {param_group['lr']:.2e}",
                    flush=True,
                )

            self.has_unfroze = True

        opt = self.optimizers()

        if len(train_batch) == 2:
            x, y = train_batch
            mask = torch.ones(y.shape[:2], device=y.device)
        else:
            x, y, mask = train_batch

        x = self.upstream_feature_extraction(x)
        x = self.fuse_channels(x)
        y_hat = self.prediction_head(x)

        task_loss = self.criterion(y_hat, y, reduction="none") * mask
        task_loss = task_loss.sum() / mask.sum()

        fused_lasso_lambda = float(
            self.algorithm_args.get("fused_lasso_lambda", 0.0)
        )

        if fused_lasso_lambda > 0:
            fl_loss = self.fused_lasso_penalty(y_hat, mask=mask)
            loss = task_loss + fused_lasso_lambda * fl_loss
        else:
            fl_loss = y_hat.new_tensor(0.0)
            loss = task_loss

        opt.zero_grad()
        self.manual_backward(loss)
        opt.step()

        self.log("train_loss", loss, prog_bar=True)
        self.log("train_task_loss", task_loss, prog_bar=False)
        self.log("train_fused_lasso", fl_loss, prog_bar=False)
        self.log(
            "train_fused_lasso_weighted",
            fused_lasso_lambda * fl_loss,
            prog_bar=False,
        )

        fl_ratio = (fused_lasso_lambda * fl_loss.detach()) / (
            task_loss.detach() + 1e-8
        )
        self.log("train_fused_lasso_ratio", fl_ratio, prog_bar=False)

        lr_logs = {}
        for param_group in opt.param_groups:
            group_name = param_group.get("name", "group")
            lr_logs[f"{group_name}_lr"] = param_group["lr"]

        self.log_dict(lr_logs, prog_bar=False)

        self._log_metrics(y, y_hat, self.metrics, step_call="train")

        return loss
    
    def on_validation_epoch_end(self):
        sch = self.lr_schedulers()
        if sch is None:
            return

        scheduler_name = self.algorithm_args.get("lr_scheduler", None)

        if scheduler_name == "ReduceLROnPlateau":
            val_loss = self.trainer.callback_metrics.get("val_loss")
            if val_loss is not None:
                sch.step(val_loss)
        else:
            sch.step()


    def validation_step(self, val_batch, batch_idx):
        if len(val_batch) == 2:
            x, y = val_batch
            mask = torch.ones(y.shape[:2]).to(y.device)
        else:
            x, y, mask = val_batch

        x = self.upstream_feature_extraction(x)   # [B, T, D, C]
        x = self.fuse_channels(x)                 # [B, T, D]
        y_hat = self.prediction_head(x)

        loss = self.criterion(y_hat, y, reduction='none') * mask
        loss = loss.sum() / mask.sum()

        self.log('val_loss', loss, prog_bar=True)
        self._log_metrics(y, y_hat, self.val_metrics, step_call='val')
        return loss

    def _log_metrics(self, y, y_hat, metrics_list, step_call):
        for metric in metrics_list:
            if type(metric) == torchmetrics.KLDivergence:
                y_hat_prob = self.output_activation(y_hat, dim=1)
                metric(
                    einops.rearrange(y, 'N S C -> (N S) C'),
                    einops.rearrange(y_hat_prob, 'N S C -> (N S) C')
                )
            else:
                if len(y_hat.shape) == 3:
                    metric(einops.rearrange(y_hat, 'N S C -> N C S'), y)
                else:
                    metric(y_hat, y)

            self.log(
                step_call + '_' + str(metric),
                metric,
                prog_bar=False,
                on_step=False,
                on_epoch=True
            )

    def _get_upstream_output_dim(self, input_dim, sequence_length=1):
        """
        input_dim: single-channel feature dimension F
        return: upstream output dim D
        """
        try:
            ph_dim = self.upstream_models[0](
                torch.rand([1, 1, input_dim])
            ).shape[-1]
        except ValueError:
            ph_dim = self.upstream_models[0]([
                torch.rand([1, 1, input_dim]),
                torch.rand([1, 1, 5])
            ]).shape[-1]
        except RuntimeError:
            ph_dim = self.upstream_models[0](
                torch.rand([1, sequence_length, input_dim])
            ).shape[-1]

        return ph_dim

    def configure_optimizers(self):
        args = self.algorithm_args

        head_lr = float(args.get("head_lr", args["lr"]))
        upstream_lr = float(args.get("upstream_lr", head_lr * 0.01))

        weight_decay = float(args.get("weight_decay", 0.0))
        upstream_weight_decay = float(args.get("upstream_weight_decay", weight_decay))

        head_params = []
        head_params += list(self.channel_fusion.parameters())
        head_params += list(self.prediction_head.parameters())

        upstream_params = []
        upstream_params += list(self.upstream_models.parameters())

        param_groups = [
            {
                "params": head_params,
                "lr": head_lr,
                "weight_decay": weight_decay,
                "name": "head",
            },
            {
                "params": upstream_params,
                "lr": upstream_lr,
                "weight_decay": upstream_weight_decay,
                "name": "upstream",
            },
        ]

        return config_optimizers(args, param_groups)
    


###########################################################################
#            Helpful globally accessible functions/classes                #
###########################################################################
class ReverseLayerF(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class LinearRelu(pl.LightningModule):
    def __init__(self, input_dim, output_dim, dropout=0.0):
        '''Simple linear layer followed by a relu activation and dropout'''
        super().__init__()
        linear = torch.nn.Linear(
            in_features=input_dim,
            out_features=output_dim
        )
        relu = torch.nn.ReLU()
        if dropout>0.0:
            dropout_layer = torch.nn.Dropout(dropout)
            self.linear_relu = torch.nn.Sequential(linear, relu, dropout_layer)
        else:
            self.linear_relu = torch.nn.Sequential(linear, relu)

    def forward(self, x):
        return self.linear_relu(x)


class Conv1DRelu(pl.LightningModule):
    def __init__(self, input_dim, num_filters, kernel_size, stride=1, padding=0, dropout=0.0):
        '''Simple Conv1D layer followed by a relu activation'''
        super().__init__()
        conv1d = torch.nn.Conv1d(
            in_channels=input_dim,
            out_channels=num_filters,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        relu = torch.nn.ReLU()
        if dropout>0.0:
            dropout_layer = torch.nn.Dropout(dropout)
            self.conv1d_relu = torch.nn.Sequential(conv1d, relu, dropout_layer)
        else:
            self.conv1d_relu = torch.nn.Sequential(conv1d, relu)

    def forward(self, x):
        return self.conv1d_relu(x)


class _MLP(pl.LightningModule):
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim):
        '''MLP implementation

        and output layer with linear activation

        '''
        super().__init__()
        layers = OrderedDict()
        _lastdim = input_dim
        for i in range(num_layers-1):
            layers[f'layer{i}'] = LinearRelu(input_dim=_lastdim,
                                             output_dim=hidden_dim)
            _lastdim = hidden_dim
        layers['out_layer'] = torch.nn.Linear(
            in_features=_lastdim,
            out_features=output_dim
        )
        self.mlp = torch.nn.Sequential(layers)

    def forward(self, x):
        return self.mlp(x)


class MaskedMultiHeadClassificationLayer(nn.Module):
    """Inference head used by the thigh activity checkpoint."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.weight = nn.Parameter(torch.empty(self.input_dim, self.output_dim))
        self.bias = nn.Parameter(torch.zeros(self.input_dim, self.output_dim))
        self.register_buffer("head_mask", torch.ones(self.input_dim))

    def forward(self, x):
        logits = x.unsqueeze(-1) * self.weight + self.bias
        mask = self.head_mask.to(dtype=x.dtype).view(1, 1, -1, 1)
        return (logits * mask).sum(dim=-2) / mask.sum(dim=-2).clamp_min(1e-8)


class InferenceMultihead(pl.LightningModule):
    """Minimal, training-free loader for a ``DownstreamMultihead`` checkpoint."""

    def __init__(self, args):
        super().__init__()
        args = dict(args)
        self.upstream_model = UpstreamModel(
            algorithm_name=args["upstream_algorithm"],
            model_path=None,
            cut_layers=args["rmv_upstream_layers"],
            weighted_sum_layer=args.get("weighted_sum_layer"),
            random_weight_init=True,
            rmv_GPE=args.get("rmv_GPE", False),
            upstream_args=args["upstream_args"],
            inference_from_checkpoint=True,
        )
        # The same module was registered under both names during training.
        self.upstream_models = nn.ModuleList([self.upstream_model])
        self.prediction_head = MaskedMultiHeadClassificationLayer(
            input_dim=args["upstream_args"]["d_model"],
            output_dim=args["output_dim"],
        )
        self.output_activation = get_activation(args.get("output_activation"))
        self.algorithm_args = args

    def forward(self, x):
        if x.ndim == 4:
            x = x.squeeze(-1)
        x = self.upstream_model(x)
        return self.output_activation(self.prediction_head(x), dim=-1)



class InputEmbeddingPosEncoding(torch.nn.Module):
    def __init__(self, args):
        '''Combined InputEmbedding and PositionalEncoding in one module'''
        super().__init__()
        self.lin_proj_layer = torch.nn.Linear(
            in_features=args['input_dim'],
            out_features=args['d_model']
        )
        self.pos_encoder = get_pos_encoder(
            args['positional_encoding'],
            d_model=args['d_model'],
            dropout=0.0
        )

    def forward(self, x):
        pe_x = self.pos_encoder(x)
        x = self.lin_proj_layer(x[0] if type(x)==list else x)
        return x + pe_x  # Input embedding + positional encoding



class PositionalEncodings(torch.nn.Module):
    def __init__(self, encoder_names, **kwargs):
        '''Sequential of  positionl encodings

        Parameters
        ----------
        encoder_names (list of str): Name of encoders to use
        kwargs (dict): additional encoder specific parameters

        '''
        super().__init__()
        self.pos_encoders = torch.nn.ModuleList()
        for _pe in encoder_names:
            try:
                pe_class = getattr(sys.modules[__name__], _pe)
            except AttributeError as e:
                raise ValueError(f'Unknown possitional encoding: {_pe}')
            self.pos_encoders.extend([
                pe_class(d_model=kwargs['d_model'], dropout=kwargs['dropout'])
            ])

    def forward(self, x):
        '''Sum of all positional encodings'''
        return sum([_pe(x) for _pe in self.pos_encoders])


class FixedEmbedding(torch.nn.Module):
    def __init__(self, c_in, d_model):
        '''General Embedding class for TemporalPositionalEncoding

        Source: https://github.com/zhouhaoyi/Informer2020/blob/main/models/embed.py
        See also: https://doi.org/10.48550/arXiv.2012.07436

        '''
        super(FixedEmbedding, self).__init__()
        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False
        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)
        self.emb = torch.nn.Embedding(c_in, d_model)
        self.emb.weight = torch.nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalPositionalEncoding(torch.nn.Module):
    def __init__(self, d_model, dropout=0.0):
        '''Positional encoding based on 5-dimensional timestamps

        Timestamps need to be of the form [month, day, weekday, hour, minute]
        Inspired by:
        Source: https://github.com/zhouhaoyi/Informer2020/blob/main/models/embed.py
        See also: https://doi.org/10.48550/arXiv.2012.07436

        '''
        super(TemporalPositionalEncoding, self).__init__()
        minute_size = 60
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        self.minute_embed = FixedEmbedding(minute_size, d_model)
        self.hour_embed = FixedEmbedding(hour_size, d_model)
        self.weekday_embed = FixedEmbedding(weekday_size, d_model)
        self.day_embed = FixedEmbedding(day_size, d_model)
        self.month_embed = FixedEmbedding(month_size, d_model)

    def forward(self, x):
        '''x needs to be tuple containing as second entry the timestamps'''
        _, x_ts = x
        x_ts = x_ts.long()
        minute_x = self.minute_embed(x_ts[:,:,4])
        hour_x = self.hour_embed(x_ts[:,:,3])
        weekday_x = self.weekday_embed(x_ts[:,:,2])
        day_x = self.day_embed(x_ts[:,:,1])
        month_x = self.month_embed(x_ts[:,:,0])
        return minute_x + hour_x + weekday_x + day_x + month_x


class AbsolutePositionalEncoding(torch.nn.Module):
    def __init__(self, d_model, dropout=0.0, max_len=10000, batch_first=True):
        '''Sinusoidal positional encoding

        Source: https://pytorch.org/tutorials/beginner/transformer_tutorial.html

        Parameters
        ----------
        d_model (int): input dimension
        dropout (float):  random zeroes input elements with probab. dropout
        max_len (int): max sequence length
        batch_first (bool): If True, then the input and output tensors are
            provided as (batch, seq, feature). Default: True (batch, seq, feature).

        '''
        super().__init__()
        self.dropout_prob = dropout
        self.dropout = torch.nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        if batch_first:
            pe = einops.rearrange(pe,'S B D -> B S D')
        self.register_buffer('pe', pe)
        self.batch_first = batch_first

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
                if batch_first else [batch_size, seq_len, embedding_dim]
        """
        if type(x) == list:
            x, _ = x  # Drop timestamp here
        if not self.batch_first:
            pe = self.pe[:x.size(0)]
        else:
            pe = self.pe[:,:x.size(1)]
        if self.dropout_prob!=0.0:
            return self.dropout(pe)
        else:
            return pe


def get_pos_encoder(encoder_names, **kwargs):
    '''Returns the required positional encoder(s)'''
    if type(encoder_names) != list:
        try:
            pe_class = getattr(sys.modules[__name__], encoder_names)
        except AttributeError as e:
            raise ValueError(f'Unknown possitional encoding: {encoder_names}')
        return pe_class(d_model=kwargs['d_model'], dropout=kwargs['dropout'])
    else:
        return PositionalEncodings(encoder_names, **kwargs)


class UpstreamModel(pl.LightningModule):
    def __init__(
        self,
        algorithm_name,
        model_path,
        cut_layers,
        weighted_sum_layer=None,
        random_weight_init=False,
        rmv_GPE=False,
        upstream_args=None,
        inference_from_checkpoint=False,
    ):
        """General purpose upstream model."""

        super().__init__()

        self.activation = {}
        self.do_weighted_sum = weighted_sum_layer is not None
        model_cls = get_model_class(algorithm_name)
        if inference_from_checkpoint:
            if upstream_args is None:
                raise ValueError(
                    "inference_from_checkpoint=True requires upstream_args. "
                    "Please make sure downstream checkpoint contains "
                    "checkpoint['hyper_parameters']['args']['upstream_args']."
                )

            print("Initialize upstream architecture from saved upstream_args")
            cp_model = model_cls(upstream_args)

        elif random_weight_init:
            print("Use random weights for upstream model")

            if upstream_args is None:
                if model_path is not None:
                    upstream_args = extract_model_args_from_checkpoint(model_path)
                else:
                    raise ValueError(
                        "upstream_args must be provided when "
                        "random_weight_init=True and model_path is None."
                    )

            cp_model = model_cls(upstream_args)

        else:
            if model_path is None:
                raise ValueError(
                    "model_path cannot be None when random_weight_init=False"
                )

            cp_model = model_cls.load_from_checkpoint(
                model_path,
                map_location="cpu",
            )

        if cut_layers > 0:
            self.upstream_model = []
            num_ws_weights = 0

            for i, l in enumerate(list(cp_model.children())[:-cut_layers]):
                if type(l) == InputEmbeddingPosEncoding and rmv_GPE:
                    new_dict_ie = {
                        "input_dim": l.lin_proj_layer.in_features,
                        "d_model": l.lin_proj_layer.out_features,
                        "positional_encoding": ["AbsolutePositionalEncoding"],
                    }
                    l = InputEmbeddingPosEncoding(new_dict_ie)

                if self.do_weighted_sum and i == weighted_sum_layer:
                    _l = [p for p in l.children()][0] \
                        if type(l) == TransformerEncoder \
                        else l

                    for j, subl in enumerate(_l.children()):
                        num_ws_weights += 1
                        subl.register_forward_hook(
                            self.get_layer_output(str(j))
                        )

                self.upstream_model.append(l)

            self.upstream_model = torch.nn.Sequential(*self.upstream_model)

        else:
            self.upstream_model = cp_model

            if self.do_weighted_sum:
                raise ValueError(
                    "weighted_sum_layer is only supported when cut_layers > 0 "
                    "in the current UpstreamModel implementation."
                )

        if self.do_weighted_sum:
            self.weighted_sum = LinearWeightedSum(num_ws_weights)

        self.frozen = False

    def get_layer_output(self, name):
        def hook(model, input, output):
            self.activation[name] = output.detach()
        return hook

    def forward(self, x):
        x = self.upstream_model(x)

        if self.do_weighted_sum:
            x = self.weighted_sum(list(self.activation.values()))

        return x

    def predict_step(self, batch, batch_idx):
        if len(batch) == 2:
            x, _ = batch
        else:
            x = batch

        return self.forward(x)

    def freeze(self):
        """Freezes all upstream model weights."""
        for param in self.parameters():
            param.requires_grad = False
        self.eval()
        self.frozen = True

    def unfreeze(self):
        """Unfreezes all upstream model weights."""
        for param in self.parameters():
            param.requires_grad = True
        self.train()
        self.frozen = False

class ChannelFusion(nn.Module):
    """
    Weighted channel fusion for x: [B, T, D, C]

    fusion_type:
        1. 'c'     : W = f(C)
        2. 'bc'    : W = f(B, C)
        3. 'dc'    : W = f(D, C)
        4. 'bdc'   : W = f(B, D, C)
        5. 'btdc'  : W = f(B, T, D, C)
    """

    def __init__(self, n_channel, d_model, fusion_type='c', hidden_dim=64):
        super().__init__()
        self.n_channel = n_channel
        self.d_model = d_model
        self.fusion_type = fusion_type.lower()

        assert self.fusion_type in ['c', 'bc', 'dc', 'bdc', 'btdc'], \
            f"Unsupported fusion_type: {self.fusion_type}"

        # 1) W only depends on C
        if self.fusion_type == 'c':
            self.channel_logits = nn.Parameter(torch.zeros(n_channel))

        # 2) W depends on B, C
        elif self.fusion_type == 'bc':
            self.sample_gate = nn.Sequential(
                nn.Linear(n_channel, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_channel)
            )

        # 3) W depends on D, C
        elif self.fusion_type == 'dc':
            self.feature_channel_logits = nn.Parameter(
                torch.zeros(d_model, n_channel)
            )

        # 4) W depends on B, D, C
        elif self.fusion_type == 'bdc':
            self.bd_gate = nn.Sequential(
                nn.Linear(n_channel, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_channel)
            )

        # 5) W depends on B, T, D, C
        elif self.fusion_type == 'btdc':
            self.btd_gate = nn.Sequential(
                nn.Linear(n_channel, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_channel)
            )

    def forward(self, x, return_weights=False):
        """
        Input:
            x: [B, T, D, C]
        Output:
            y: [B, T, D]
        """
        assert x.dim() == 4, f"Expected [B, T, D, C], got {x.shape}"
        B, T, D, C = x.shape
        assert C == self.n_channel, \
            f"Expected C == {self.n_channel}, got {C}"
        assert D == self.d_model, \
            f"Expected D == {self.d_model}, got {D}"

        # 1) W = f(C)
        if self.fusion_type == 'c':
            w = F.softmax(self.channel_logits, dim=0)         # [C]
            y = (x * w.view(1, 1, 1, C)).sum(dim=-1)          # [B, T, D]

        # 2) W = f(B, C)
        elif self.fusion_type == 'bc':
            pooled = x.mean(dim=(1, 2))                       # [B, C]
            logits = self.sample_gate(pooled)                 # [B, C]
            w = F.softmax(logits, dim=-1)
            y = (x * w[:, None, None, :]).sum(dim=-1)         # [B, T, D]

        # 3) W = f(D, C)
        elif self.fusion_type == 'dc':
            w = F.softmax(self.feature_channel_logits, dim=-1)  # [D, C]
            y = (x * w[None, None, :, :]).sum(dim=-1)           # [B, T, D]

        # 4) W = f(B, D, C)
        elif self.fusion_type == 'bdc':
            pooled = x.mean(dim=1)                            # [B, D, C]
            logits = self.bd_gate(pooled)                     # [B, D, C]
            w = F.softmax(logits, dim=-1)
            y = (x * w[:, None, :, :]).sum(dim=-1)            # [B, T, D]

        # 5) W = f(B, T, D, C)
        elif self.fusion_type == 'btdc':
            logits = self.btd_gate(x)                         # [B, T, D, C]
            w = F.softmax(logits, dim=-1)
            y = (x * w).sum(dim=-1)                           # [B, T, D]

        if return_weights:
            return y, w
        return y

class LinearWeightedSum(torch.nn.Module):
    def __init__(self, n_inputs):
        '''Weighted sum of given inputs'''
        super(LinearWeightedSum, self).__init__()
        self.weights = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.Tensor([1/n_inputs])) for i in range(n_inputs)]
        )

    def forward(self, input):
        return sum([self.weights[i]*input[i] for i in range(len(input))])


class ModuleListWithForward(torch.nn.ModuleList):
    def __init__(self):
        '''ModuleList with forward function

        It assumes that all modules in the list get exactly the same input

        '''
        super(ModuleListWithForward, self).__init__()

    def forward(self, x):
        '''Applies x to each module'''
        return [m(x) for m in self]
    

class WeightedCrossEntropyLoss(nn.Module):
    def __init__(self, class_weights=None):
        super().__init__()
        if class_weights is not None:
            self.register_buffer(
                "class_weights",
                torch.tensor(class_weights, dtype=torch.float32)
            )
        else:
            self.class_weights = None

    def forward(self, logits, targets, reduction='mean'):
        """
        logits: [B, T, C] or [N, C]
        targets: [B, T] or [N]
        returns:
            reduction='none' -> [B, T] or [N]
        """
        original_shape = targets.shape

        if logits.dim() == 3:
            logits = logits.reshape(-1, logits.shape[-1])
            targets = targets.reshape(-1)

        loss = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction='none'
        )

        if reduction == 'none':
            return loss.reshape(original_shape)
        if reduction == 'sum':
            return loss.sum()
        return loss.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, class_weights=None):
        super().__init__()
        self.gamma = gamma
        if class_weights is not None:
            self.register_buffer(
                "class_weights",
                torch.tensor(class_weights, dtype=torch.float32)
            )
        else:
            self.class_weights = None

    def forward(self, logits, targets, reduction='mean'):
        """
        logits: [B, T, C] or [N, C]
        targets: [B, T] or [N]
        returns:
            reduction='none' -> [B, T] or [N]
        """
        original_shape = targets.shape

        if logits.dim() == 3:
            logits = logits.reshape(-1, logits.shape[-1])
            targets = targets.reshape(-1)

        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction='none'
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if reduction == 'none':
            return focal_loss.reshape(original_shape)
        if reduction == 'sum':
            return focal_loss.sum()
        return focal_loss.mean()

def build_loss(args):
    loss_name = args['loss']

    if loss_name == 'WeightedCrossEntropyLoss':
        return WeightedCrossEntropyLoss(
            class_weights=args.get('class_weights_vector', None)
        )

    if loss_name == 'FocalLoss':
        return FocalLoss(
            gamma=args.get('focal_gamma', 2.0),
            class_weights=args.get('class_weights_vector', None)
        )

    # backward compatibility
    return get_loss(loss_name)

class LossList:
    def __init__(self, fct_name_list):
        '''Callable loss function list

        Each function in fct list is expected to receive target,prediction
        and return a float

        Parameters
        ----------
        fct_name_list (list of str)

        '''
        if type(fct_name_list)!=list:
            fct_name_list = [fct_name_list]
        self.fct_list = []
        for loss_name in fct_name_list:
            if loss_name == 'CrossEntropyLoss':
                self.fct_list.append(torch.nn.functional.cross_entropy)
            elif loss_name == 'BinaryCrossEntropyLoss':
                self.fct_list.append(torch.nn.functional.binary_cross_entropy_with_logits)
            elif loss_name == 'L1':
                self.fct_list.append(torch.nn.functional.l1_loss)
            elif loss_name == 'L2':
                self.fct_list.append(torch.nn.functional.mse_loss)
            elif loss_name == 'BCEWithLogitsLoss':
                self.fct_list.append(torch.nn.functional.binary_cross_entropy_with_logits)
            elif loss_name == 'maskedL1':
                reduction = 'mean'  # Maybe consider more than mean
                def masked_l1_loss(output, target, **kwargs):
                    assert len(target) == 2, \
                            'target has to be tuple containing target and mask'
                    target, mask = target[0], target[1]
                    mask_sum = torch.sum(mask, axis=(1,2))
                    mask_sum = torch.where(
                        mask_sum==0,
                        torch.ones_like(mask_sum),
                        mask_sum
                    )  # Avoid div by zero
                    res = (torch.sum(mask*torch.abs(output-target), axis=(1,2)))
                    res = res / mask_sum
                    if reduction == 'mean':
                        return torch.mean(res)
                    else:
                        return res
                self.fct_list.append(masked_l1_loss)
            elif loss_name == 'maskedL2':
                reduction = 'mean'  # Maybe consider more than mean
                def masked_l2_loss(output, target, **kwargs):
                    assert len(target) == 2, \
                            'target has to be tuple containing target and mask'
                    target, mask = target[0], target[1]
                    mask_sum = torch.sum(mask, axis=(1,2))
                    mask_sum = torch.where(
                        mask_sum==0,
                        torch.ones_like(mask_sum),
                        mask_sum
                    )  # Avoid div by zero
                    res = (torch.sum(mask*torch.square(output-target), axis=(1,2)))
                    res = res / mask_sum
                    if reduction == 'mean':
                        return torch.mean(res)
                    else:
                        return res
                self.fct_list.append(masked_l2_loss)
            else:
                raise ValueError(f'Loss {loss_name} not implemented')

    def __call__(self, pred, target, reduction='mean'):
        '''Sums up all losses in fct_list

        pred and target have to have the same number of entries as number
        of loss functions in fct_list

        '''
        if len(self.fct_list)==1:
            loss_fct = self.fct_list[0]
            y_hat = pred
            y = target
            if loss_fct==torch.nn.functional.cross_entropy and len(y_hat.shape)==3:
                y_hat = einops.rearrange(y_hat, 'N S C -> N C S')
                if len(y.shape)==len(y_hat.shape):
                    # reshape required if target provided in probabilities
                    y = einops.rearrange(y, 'N S C -> N C S')
            return loss_fct(y_hat, y, reduction=reduction)
        losses = []
        for i, loss_fct in enumerate(self.fct_list):
            y_hat = pred[i]
            y = target[i]
            # reshape required for correct cross entropy loss computation:
            # [batch_size, seq_len, num_classes] -> [batch_size, num_classes, seq_len]
            if loss_fct==torch.nn.functional.cross_entropy and len(y_hat.shape)==3:
                y_hat = einops.rearrange(y_hat, 'N S C -> N C S')
                if len(y.shape)==len(y_hat.shape):
                    # reshape required if target provided in probabilities
                    y = einops.rearrange(y, 'N S C -> N C S')
            losses.append(loss_fct(y_hat, y, reduction=reduction))
        return sum(losses)


class ActivationList:
    def __init__(self, fct_name_list):
        '''Callable activation function list

        Parameters
        ----------
        fct_name_list (list of str)

        '''
        if type(fct_name_list)!=list:
            fct_name_list = [fct_name_list]
        self.fct_list = []
        for activation_name in fct_name_list:
            if activation_name == 'softmax':
                print('Softmax output activation')
                self.fct_list.append(torch.nn.functional.softmax)
            elif activation_name is None or activation_name=='identity':
                print('No output activation')
                def identity(x, *args, **kwargs):
                    return x
                self.fct_list.append(identity)
            else:
                raise ValueError(f'Activation {activation_name} not implemented')

    def __call__(self, x, dim):
        '''Applies each activation to each x

        x has to have the same number of elements as fct_list

        '''
        if len(self.fct_list) == 1:
            return self.fct_list[0](x, dim=dim)
        return [act(x[i], dim=dim) for i, act in enumerate(self.fct_list)]


###########################################################################
#                        Custom LR Scheduler                              #
###########################################################################
class WarmupSqrtLRSchedule(torch.optim.lr_scheduler._LRScheduler):
    '''Linear warmup and decrease afterwards using inverse sqrt step num

    Source:
    https://github.com/jadore801120/attention-is-all-you-need-pytorch/blob/master/transformer/Optim.py

    '''
    def __init__(self, optimizer, lr_mul, d_model,
                 n_warmup_steps, total_step_count=None):
        self.optimizer = optimizer
        self.lr_mul = lr_mul
        self.d_model = d_model
        if n_warmup_steps < 1:
            # n_warmup_steps seen as percentage
            if total_step_count is None:
                raise ValueError('total_step_count cannot be None when ' \
                                 'n_warmup_steps between 0 and 1')
            self.n_warmup_steps = int(n_warmup_steps * total_step_count)
        else:
            self.n_warmup_steps = n_warmup_steps
        print(f'Num Warmup Steps: {self.n_warmup_steps}')
        self.n_steps = 0

    def step(self):
        ''' Learning rate scheduling per step '''
        self.n_steps += 1
        lr = self.lr_mul * self._get_lr_scale()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def _get_lr_scale(self):
        d_model = self.d_model
        n_steps, n_warmup_steps = self.n_steps, self.n_warmup_steps
        return (d_model ** -0.5) * min(n_steps ** (-0.5), n_steps * n_warmup_steps ** (-1.5))


class LinearWUSchedule(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, initial_learning_rate,
                 decay_steps, end_learning_rate=0, warmup=0):
        self.optimizer = optimizer
        self.initial_learning_rate = initial_learning_rate
        self.decay_steps = decay_steps
        self.end_learning_rate = end_learning_rate
        self.warmup = warmup
        self.n_steps = 1
        assert 0 <= warmup < 1

    def step(self):
        self.n_steps += 1
        progress = min(self.n_steps/self.decay_steps, 1)
        progress_wu = progress / (self.warmup + 1e-6)
        lr_wu = (
            (1 - progress_wu) * self.end_learning_rate +
            progress_wu * self.initial_learning_rate
        )
        progress_cd = (progress - self.warmup) / (1 - self.warmup)
        lr_cd = (
            (1 - progress_cd) * self.initial_learning_rate +
            progress_cd * self.end_learning_rate
        )
        lr = lr_wu if progress<self.warmup else lr_cd
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr


class ExponentialSchedule(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, init_lr, decay_steps, decay_rate):
        '''Exponential schedule similar to tensorflow's ExponentialDecay'''
        self.optimizer = optimizer
        self.decay_steps = decay_steps
        self.decay_rate = decay_rate
        self.init_lr = init_lr
        self.n_steps = 0

    def step(self):
        self.n_steps += 1
        lr = self.init_lr * self.decay_rate**(self.n_steps/self.decay_steps)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr


def get_loss(loss_name):
    return LossList(loss_name)


def get_activation(activation_name):
    return ActivationList(activation_name)


def apply_seq_operation(x, operation_name, dim=1):
    '''Applies operation on seq dimension

    If None, nothing is done and all seq samples are just forwarded.
    If mean, all seq elements are averaged.
    If max, max pooling on seq dimension
    If last, last element in seq selected
    If flatten, seq is flattened with feature/channel dim

    Parameters
    ----------
    x (tensor): shape [batch_size, seq_len, feature_dim]
    operation_name (str): Name of operation to apply on seq elements.
        None="seq elements just forwarded (no operation applied)"
    dim (int): Which dim is the seq dim (default 1)

    Returns
    -------
    operation(x)

    '''
    if operation_name is None:
        return x
    elif operation_name=='mean':
        return torch.mean(x, dim=dim)
    elif operation_name=='max':
        return torch.max(x, dim=dim)[0]
    elif operation_name=='last':
        return torch.select(x, dim=dim, index=-1)
    elif operation_name=='flatten':
        return torch.flatten(x, start_dim=dim)
    else:
        raise ValueError(f'Seq operation {operation_name} not implemented')


def config_optimizers(args, params):
    ##### Params #####
    if callable(params):
        optimizer_params = params()
    else:
        optimizer_params = params

    ##### Optimizer #####
    opt_name = args['optimizer']

    if opt_name == 'Adam':
        optimizer = torch.optim.Adam(
            optimizer_params,
            lr=float(args['lr']),
            betas=(0.9, 0.98),
            eps=1e-08,
            weight_decay=float(args['weight_decay'])
        )

    elif opt_name == 'AdamW':
        optimizer = torch.optim.AdamW(
            optimizer_params,
            lr=float(args['lr']),
            betas=(0.9, 0.98),
            eps=1e-08,
            weight_decay=float(args['weight_decay'])
        )

    elif opt_name == 'SGD':
        optimizer = torch.optim.SGD(
            optimizer_params,
            lr=float(args['lr'])
        )

    elif opt_name == 'RMSProp':
        optimizer = torch.optim.RMSprop(
            optimizer_params,
            lr=float(args['lr']),
            weight_decay=float(args['weight_decay'])
        )

    elif opt_name == 'Adadelta':
        optimizer = torch.optim.Adadelta(
            optimizer_params,
            lr=float(args['lr']),
            weight_decay=float(args['weight_decay'])
        )

    else:
        raise ValueError(f'Optimizer {opt_name} not implemented')
    ##### Lr scheduler #####
    scheduler_name = args['lr_scheduler']
    if scheduler_name is None:
        return optimizer
    elif scheduler_name == 'ExponentialLR':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=optimizer,
            gamma=0.1,
            verbose=False
        )
    elif scheduler_name == 'ExponentialTFDecay':
        scheduler = ExponentialSchedule(
            optimizer=optimizer,
            init_lr=float(args['lr']),
            decay_steps=args['lr_decay_steps'] if 'lr_decay_steps' in args else 200,
            #decay_steps=args['total_step_count']//args['epochs'],
            #decay_rate=0.9
            decay_rate=args['lr_decay_rate'] if 'lr_decay_rate' in args else 0.8
        )
    elif scheduler_name == 'WarmupSqrtLRSchedule':
        scheduler = WarmupSqrtLRSchedule(
            optimizer=optimizer,
            lr_mul=1.0,
            d_model=args['d_model'],
            n_warmup_steps=0.01,  # First 1% of all steps
            total_step_count=args['total_step_count']
        )
    elif scheduler_name == 'LinearWUSchedule':
        scheduler = LinearWUSchedule(
            optimizer=optimizer,
            initial_learning_rate=float(args['lr']),
            decay_steps=args['total_step_count'],
            end_learning_rate=float(args['lr'])*0.01,
            warmup=0.07
        )
    elif scheduler_name == 'StepLR':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer=optimizer,
            step_size=args['total_step_count']//args['epochs'],
            gamma=args['lr_decay_rate'] if 'lr_decay_rate' in args else 0.9
        )
    elif scheduler_name == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer,
            mode='min',
            factor=float(args['lr_scheduler_factor']) if 'lr_scheduler_factor' in args else 0.5,
            patience=int(args['lr_scheduler_patience']) if 'lr_scheduler_patience' in args else 3,
            min_lr=float(args['lr_scheduler_min_lr']) if 'lr_scheduler_min_lr' in args else 1e-6,
        )
    else:
        raise ValueError(f'scheduler {scheduler_name} not implemented')
    if scheduler_name == 'ReduceLROnPlateau':
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss"
            }
        }
    return [optimizer], [scheduler]


def init_metrics(metrics, args):
    '''Inits metrics

    Parameters
    ----------
    metrics (list of str)
    **kwargs: additional parameters for metrics

    Returns
    -------
    torch.nn.ModuleList of metrics

    '''
    metrics_modules = torch.nn.ModuleList()
    if metrics is None: return metrics_modules
    if 'Accuracy' in metrics:
        metrics_modules.extend([
            torchmetrics.Accuracy(
                task='multiclass',
                average='micro',
                multidim_average='global',
                num_classes=args['output_dim']
            )]
        )
    if 'F1Score' in metrics:
        metrics_modules.extend([
            torchmetrics.F1Score(
                task='multiclass',
                average='macro',
                multidim_average='global',
                num_classes=args['output_dim']
            )]
        )
    if 'Precision' in metrics:
        metrics_modules.extend([
            torchmetrics.Precision(
                task='multiclass',
                average='macro',
                multidim_average='global',
                num_classes=args['output_dim']
            )]
        )
    if 'Recall' in metrics:
        metrics_modules.extend([
            torchmetrics.Recall(
                task='multiclass',
                average='macro',
                multidim_average='global',
                num_classes=args['output_dim']
            )]
        )
    if 'KLD' in metrics:
        metrics_modules.extend([
            torchmetrics.KLDivergence(
                log_prob=True,
                reduction='mean'
            )]
        )
    return metrics_modules

def get_pred_head(
    num_layers,
    input_dim=None,
    output_dim=None,
    hidden_dim=None
):
    '''Either an MLP with num_layers layers or Identity if num_layers=0

    If output_dim is a list, a ModuleListWithForward with prediction head
    for each output_dim is returned.

    '''
    if type(output_dim)!=list:
        if num_layers == 0:
            print('No prediction head')
            return torch.nn.Identity()
        else:
            return _MLP(
                num_layers=num_layers,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim
            )
    else:
        pred_heads = ModuleListWithForward()
        for out_dim in output_dim:
            if num_layers == 0:
                print('No prediction head')
                pred_heads.extend([torch.nn.Identity()])
            else:
                pred_heads.extend([
                    _MLP(
                        num_layers=num_layers,
                        input_dim=input_dim,
                        hidden_dim=hidden_dim,
                        output_dim=out_dim
                    )
                ])
        return pred_heads



from pytorch_lightning.loggers import Logger as LightningLoggerBase
from lightning_fabric.utilities.rank_zero import rank_zero_only as rank_zero_experiment
from pytorch_lightning.utilities import rank_zero_only

class MetricsHistoryLogger(LightningLoggerBase):
    def __init__(self):
        super().__init__()
        self.history = collections.defaultdict(list)

    @property
    def name(self):
        return 'MetricsHistoryLogger'

    @property
    def version(self):
        return "0.1"

    @rank_zero_only
    def log_hyperparams(self, params):
        pass

    @rank_zero_only
    def save(self):
        pass

    @rank_zero_only
    def finalize(self, status):
        pass

    @rank_zero_only
    def log_metrics(self, metrics, step):
        for metric_name, metric_value in metrics.items():
            if metric_name != 'epoch':
                self.history[metric_name].append(metric_value)
            else:
                if (not len(self.history['epoch']) or
                    not self.history['epoch'][-1] == metric_value):
                    self.history['epoch'].append(metric_value)
                else:
                    pass
        return


class TransformerEncoderLayer(torch.nn.TransformerEncoderLayer):
    '''Own TransformerEncoderLayer implementation to return attention weights'''

    def forward(self, src, src_mask=None,
                src_key_padding_mask=None,
                output_attention=False):
        '''Adapted forward to return attention weights if needed'''
        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf

        if (src.dim() == 3 and not self.norm_first and not self.training and
            self.self_attn.batch_first and
            self.self_attn._qkv_same_embed_dim and self.activation_relu_or_gelu and
            self.norm1.eps == self.norm2.eps and
            ((src_mask is None and src_key_padding_mask is None)
             if src.is_nested
             else (src_mask is None or src_key_padding_mask is None))):
            tensor_args = (
                src,
                self.self_attn.in_proj_weight,
                self.self_attn.in_proj_bias,
                self.self_attn.out_proj.weight,
                self.self_attn.out_proj.bias,
                self.norm1.weight,
                self.norm1.bias,
                self.norm2.weight,
                self.norm2.bias,
                self.linear1.weight,
                self.linear1.bias,
                self.linear2.weight,
                self.linear2.bias,
            )
            if (not torch.overrides.has_torch_function(tensor_args) and
                    # We have to use a list comprehension here because TorchScript
                    # doesn't support generator expressions.
                    all([(x.is_cuda or 'cpu' in str(x.device)) for x in tensor_args]) and
                    (not torch.is_grad_enabled() or all([not x.requires_grad for x in tensor_args]))):
                return torch._transformer_encoder_layer_fwd(
                    src,
                    self.self_attn.embed_dim,
                    self.self_attn.num_heads,
                    self.self_attn.in_proj_weight,
                    self.self_attn.in_proj_bias,
                    self.self_attn.out_proj.weight,
                    self.self_attn.out_proj.bias,
                    self.activation_relu_or_gelu == 2,
                    False,  # norm_first, currently not supported
                    self.norm1.eps,
                    self.norm1.weight,
                    self.norm1.bias,
                    self.norm2.weight,
                    self.norm2.bias,
                    self.linear1.weight,
                    self.linear1.bias,
                    self.linear2.weight,
                    self.linear2.bias,
                    src_mask if src_mask is not None else src_key_padding_mask,
                )
        x = src
        if self.norm_first:
            sa, aw = self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
            x = x + sa
            x = x + self._ff_block(self.norm2(x))
        else:
            sa, aw = self._sa_block(x, src_mask, src_key_padding_mask)
            x = self.norm1(x + sa)
            x = self.norm2(x + self._ff_block(x))

        if output_attention:
            return x, aw
        else:
            return x

    # self-attention block
    def _sa_block(self, x, attn_mask, key_padding_mask):
        x, aw = self.self_attn(x, x, x,
                           attn_mask=attn_mask,
                           key_padding_mask=key_padding_mask,
                           need_weights=True,
                           average_attn_weights=False)
        return self.dropout1(x), aw


class TransformerEncoder(torch.nn.TransformerEncoder):
    '''Own TransformerEncoder implementation to return attention weights'''

    def forward(self, src, mask=None, src_key_padding_mask=None, output_attention=False):
        '''Extended forward of nn.TransformerEncoder to return attention_weights if needed'''
        output = src
        convert_to_nested = False
        first_layer = self.layers[0]
        if isinstance(first_layer, torch.nn.TransformerEncoderLayer):
            if (not first_layer.norm_first and not first_layer.training and
                    first_layer.self_attn.batch_first and
                    first_layer.self_attn._qkv_same_embed_dim and first_layer.activation_relu_or_gelu and
                    first_layer.norm1.eps == first_layer.norm2.eps and
                    src.dim() == 3 and self.enable_nested_tensor) :
                if src_key_padding_mask is not None and not output.is_nested and mask is None:
                    tensor_args = (
                        src,
                        first_layer.self_attn.in_proj_weight,
                        first_layer.self_attn.in_proj_bias,
                        first_layer.self_attn.out_proj.weight,
                        first_layer.self_attn.out_proj.bias,
                        first_layer.norm1.weight,
                        first_layer.norm1.bias,
                        first_layer.norm2.weight,
                        first_layer.norm2.bias,
                        first_layer.linear1.weight,
                        first_layer.linear1.bias,
                        first_layer.linear2.weight,
                        first_layer.linear2.bias,
                    )
                    if not torch.overrides.has_torch_function(tensor_args):
                        if not torch.is_grad_enabled() or all([not x.requires_grad for x in tensor_args]):
                            if output.is_cuda or 'cpu' in str(output.device):
                                convert_to_nested = True
                                output = torch._nested_tensor_from_mask(output, src_key_padding_mask.logical_not())
        attention_weights = []
        for mod in self.layers:
            if convert_to_nested:
                output = mod(output, src_mask=mask,
                             output_attention=output_attention)
            else:
                output = mod(output, src_mask=mask,
                             src_key_padding_mask=src_key_padding_mask,
                             output_attention=output_attention)
            if output_attention:
                output, aw = output
                attention_weights.append(aw)

        if convert_to_nested:
            output = output.to_padded_tensor(0.)

        if self.norm is not None:
            output = self.norm(output)

        if output_attention:
            return output, attention_weights
        else:
            return output

def extract_model_args_from_checkpoint(checkpoint_path):
    """
    Extract model architecture args from a Lightning checkpoint.

    Expected checkpoint formats:
        checkpoint["hyper_parameters"]["args"]
        checkpoint["hyper_parameters"]
    """

    if checkpoint_path is None:
        raise ValueError("checkpoint_path is None.")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    hparams = ckpt.get("hyper_parameters", {})

    if "args" in hparams:
        args = hparams["args"]
    elif "algorithm_args" in hparams:
        args = hparams["algorithm_args"]
    else:
        args = hparams

    if args is None or len(args) == 0:
        raise ValueError(
            f"Could not find model args in checkpoint: {checkpoint_path}"
        )

    return dict(args)


def attach_upstream_args_from_ckpt(args):
    """
    During downstream training:
    - YAML only needs upstream_model_path.
    - This function reads upstream architecture args from the upstream ckpt.
    - Then these args are saved inside the downstream checkpoint.

    During inference:
    - upstream_args should already be inside the downstream checkpoint.
    """

    args = dict(args)

    if args.get("upstream_args", None) is not None:
        return args

    upstream_model_path = args.get("upstream_model_path", None)

    if upstream_model_path is None:
        return args

    args["upstream_args"] = extract_model_args_from_checkpoint(
        upstream_model_path
    )

    return args
