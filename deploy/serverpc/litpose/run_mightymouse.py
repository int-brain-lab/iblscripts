import argparse
from pathlib import Path

from iblvideo import download_mm_models, mighty_mouse


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Mighty Mouse for mp4 file')
    parser.add_argument('file_mp4', help='mp4 file to run Mighty Mouse on')
    parser.add_argument('overwrite', help='whether to force overwrite existing intermediate outputs')
    args = parser.parse_args()

    file_mp4 = Path(args.file_mp4)
    path_models = download_mm_models()

    mighty_mouse(file_mp4, ckpts_path=path_models, force=args.overwrite == 'True')
