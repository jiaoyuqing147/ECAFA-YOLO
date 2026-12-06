# Dataset splits and class mappings

Each dataset directory contains three text files with one image ID (filename without extension) per line. Match IDs as strings to preserve the leading zeros in GTSDB filenames. The files identify the final image sets used in this study.

| Dataset | Training images | Validation images | Test images |
| --- | ---: | ---: | ---: |
| [TT100K](TT100K/) | 4,838 | 3,014 | 1,191 |
| [GTSDB](GTSDB/) | 524 | 108 | 109 |

## TT100K

Use the 2021 annotations. IDs in `train.txt` and `test.txt` refer to the original training partition. IDs in `val.txt` refer to the original test partition. To reproduce the labels, retain annotations whose category names occur in `classes.csv` and assign their `yolo_class_id`. The `source_class_id` column is the zero-based index of each name in the original `annotations_all.json` types list. Training, validation and test contain annotated instances of 130, 125 and 130 classes, respectively.

## GTSDB

Match the IDs to the original GTSDB image filename stems. The study uses a custom split of 741 annotated images. The class IDs in `classes.csv` are the original GTSDB annotation IDs and are used unchanged in the YOLO labels. Training, validation and test contain annotated instances of 43, 39 and 38 classes, respectively.
