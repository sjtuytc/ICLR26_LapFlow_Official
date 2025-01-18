# generate npz file
python test_fid_inference_part.py

# get FID scores
python openai_evaluator.py data/imagenet/gt_npz/VIRTUAL_imagenet256_labeled.npz exp/baseline_sep_18/test_images.npz
# python openai_evaluator.py data/imagenet/gt_npz/VIRTUAL_imagenet256_labeled.npz exp/test_1.npz
