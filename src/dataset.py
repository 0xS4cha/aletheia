from monai.apps import download_and_extract
import glob
import os
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Spacingd,
    ScaleIntensityRanged, CropForegroundd, RandCropByPosNegLabeld
)
from monai.data import CacheDataset, DataLoader

class dataset:
	def __init__(self):
		pass
	
	def download(self):
		resource = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task06_Lung.tar"
		download_and_extract(url=resource, filepath="data/Task06_Lung.tar", output_dir="data/")
		# resource = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
		# download_and_extract(resource, "data/Task01_BrainTumour.tar", "data/")

	def get_dataloaders(data_dir: str, batch_size: int = 2):
		images = sorted(glob.glob(os.path.join(data_dir, "imagesTr", "*.nii.gz")))
		labels = sorted(glob.glob(os.path.join(data_dir, "labelsTr", "*.nii.gz")))
		data_dicts = [{"image": img, "label": lbl} for img, lbl in zip(images, labels)]

		train_files, val_files = data_dicts[:-5], data_dicts[-5:] 

		train_transforms = Compose([
			LoadImaged(keys=["image", "label"]),
			EnsureChannelFirstd(keys=["image", "label"]),
			ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=400, b_min=0.0, b_max=1.0, clip=True),
			CropForegroundd(keys=["image", "label"], source_key="image"),
			Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
			RandCropByPosNegLabeld(
				keys=["image", "label"],
				label_key="label",
				spatial_size=(96, 96, 96),
				pos=1, neg=1, num_samples=4
			)
		])

		val_transforms = Compose([ ... ])

		train_ds = CacheDataset(data=train_files, transform=train_transforms, cache_rate=1.0)
		train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
		val_ds = CacheDataset(data=val_files, transform=val_transforms, cache_rate=1.0)
		val_loader = DataLoader(val_ds, batch_size=1)

		return train_loader, val_loader