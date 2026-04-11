from monai.apps import download_and_extract

class dataset:
	def __init__(self):
		pass
	
	def download(self):
		resource = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
		md5 = "2470d90a0da1212871f9a0d8563411de"

		download_and_extract(resource, "data/Task01_BrainTumour.tar", "data/")