RUN        := uv run aletheia
CONFIG     := config/default.yaml
TASK_DIR   := data/Task01_BrainTumour
CHECKPOINT := data/checkpoints/best_model.pt
PREDS      := data/outputs/preds
CASE       := BRATS_001
IMAGE      := $(TASK_DIR)/imagesTr/$(CASE).nii.gz

all: install

install:
	uv sync

download:
	$(RUN) download --config $(CONFIG)

train:
	$(RUN) train --config $(CONFIG)

resume:
	$(RUN) train --config $(CONFIG) --resume $(CHECKPOINT)

predict:
	$(RUN) predict $(IMAGE) --config $(CONFIG) --checkpoint $(CHECKPOINT) --output-dir $(PREDS)

view:
	$(RUN) view $(TASK_DIR)/imagesTr --config $(CONFIG)

view-3d:
	$(RUN) view-3d $(IMAGE) --config $(CONFIG)

view-pred:
	$(RUN) view-pred $(IMAGE) --config $(CONFIG) --pred-dir $(PREDS) --label-dir $(TASK_DIR)/labelsTr

test:
	uv run pytest

lint:
	uv run flake8 src tests
	uv run mypy src

docker-build:
	docker build -t aletheia:latest .

docker-run:
	docker run --rm -v $(PWD)/data:/app/data aletheia:latest predict /app/$(IMAGE) --checkpoint /app/$(CHECKPOINT) --output-dir /app/$(PREDS)

clean:
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache dist build *.egg-info

fclean: clean
	rm -rf $(PREDS) .venv

re: fclean all

.PHONY: all install download train resume predict view view-3d view-pred test lint docker-build docker-run clean fclean re
