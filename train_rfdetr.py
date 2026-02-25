import rfdetr
from rfdetr import RFDETRBase

model = RFDETRBase()

model.train(
    project="RF-DETR_Training",
    dataset_dir=".",
    epochs=200,
    batch_size=8,
    grad_accum_steps=4,
    lr=1e-4,
    output_dir="STRAIGHT_DETR_200epochs_LATEST",
    resume="STRAIGHT_DETR_200epochs_LATEST",
    early_stopping=True,
)