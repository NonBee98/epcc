## Usage

### Prepraration
Python version >=3.9 is required.

### Dataset
The PolyU Pure Color Constancy Dataset V2 can be downloaded from [here](https://1drv.ms/u/c/73ea3202965da3e5/EdiFeWl15_lKrSfoeilDu8cBiIgizFL5MrMVUjSHZKctyA?e=RSEN4C).

#### Install dependencies
```bash
pip install --upgrade -r requirements.txt
```
### Running evaluation script

```bash
python evaluate.py \
  --test_dir <path> \
  --out_dir <path>
```
Options:
- `--test_dir` (optional): dataset directory for testing, default is `input` folder. Test images should be in `dng` format
- `--out_dir` (optional): where to save the output images, default is `output` folder.
- `--ckpt` (optional): path to the model weight file for testing, default is `checkpoints/best.ckpt`.
- `--channels` (optional): number of used spectrum channels, should be same as training.
- `--post_process` (optional): whether to apply post-processing to the output white points (e.g. avoiding extreme values), default is `Flase`.

For example:
```bash
python evaluate.py --test_dir input --out_dir output    
```

### Runing training script

```bash
python train.py \
  --data_dir <path> \
  --val_dir <path> \
  --channels <int> \
  --epochs <int> \
  --batch_size <int> \
  --lr <float> \
  --model_name <str>
```
Options:
- `--data_dir` (required): dataset directory for training
- `--val_dir` (required): dataset directory for validation
- `--epochs` (optional): number of epochs to train, default is 300.
- `--batch_size` (optional): batch size for training, default is 32.
- `--lr` (optional): learning rate for training, default is 0.002.
- `--resume` (optional): whether to resume training from a previous checkpoint, default is False.

Other more options can be found in `args.py`.

For example:
```bash
python train.py --data_dir train --val_dir val --epochs 300 --batch_size 32 --lr 0.002
```