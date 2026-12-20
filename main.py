"""VeloPert CLI entry point."""
import argparse
import os
import sys

# Make `velopert_*` packages importable when launched as `python main.py`.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from velopert_utils.paths import DEFAULT_DATA_PATH, DEFAULT_DRUG_FEAT_PATH


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='VeloPert: Drug Perturbation Prediction')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'eval', 'predict'], help='train, eval, or predict')

    # Training
    parser.add_argument('--epochs', type=int, default=1000, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--split', type=str, default='split_1', help='Data split name')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device (e.g. cuda:0, cpu)')

    # Model
    parser.add_argument('--model', type=str, default='velopert',
                        choices=['velopert', 'cond_latent_ode'],
                        help='Model architecture')
    parser.add_argument('--latent_dim', type=int, default=256, help='Latent dimension')
    parser.add_argument('--drug_dim', type=int, default=128, help='Drug embedding dimension')

    # Final model knobs. ``use_ode`` is kept for script compatibility; False is no longer supported.
    parser.add_argument('--use_ode', type=lambda s: s.lower() != 'false',
                        default=True, help='Use the Neural ODE; final VeloPert requires True')
    parser.add_argument('--dec_time', type=str, default='smooth',
                        choices=['smooth', 'sincos', 'none'],
                        help='Decoder time path')
    parser.add_argument('--w_dir', type=float, default=1.0, help='Direction loss weight')
    parser.add_argument('--w_deg', type=float, default=5.0, help='Degree-MSE loss weight')
    parser.add_argument('--tag', type=str, default='', help='Checkpoint name suffix')
    parser.add_argument('--model_path', type=str, default='', help='Optional checkpoint path for eval or predict')
    parser.add_argument('--output_path', default='result/predictions.npy',
                        help='Prediction output (.npy or .h5ad)')
    parser.add_argument('--pretrained_path', type=str, default='',
                        help='Optional checkpoint path used to initialize training')

    # Data
    parser.add_argument('--data_path', type=str, default=str(DEFAULT_DATA_PATH),
                        help='Path to h5ad data')
    parser.add_argument('--drug_feat_path', type=str, default=str(DEFAULT_DRUG_FEAT_PATH),
                        help='Path to drug features npy')
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == 'train':
        from scripts.train import train
        train(args)
    elif args.mode == 'eval':
        from scripts.eval import evaluate
        evaluate(args)
    elif args.mode == 'predict':
        from scripts.eval import predict
        predict(args)


if __name__ == '__main__':
    main()
