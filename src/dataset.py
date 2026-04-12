from monai.apps import download_and_extract

class dataset:
	def __init__(self):
		pass
	
	def download(self):
		resource = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task06_Lung.tar"
		download_and_extract(url=resource, filepath="data/Task06_Lung.tar", output_dir="data/")
		# resource = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
		# download_and_extract(resource, "data/Task01_BrainTumour.tar", "data/")