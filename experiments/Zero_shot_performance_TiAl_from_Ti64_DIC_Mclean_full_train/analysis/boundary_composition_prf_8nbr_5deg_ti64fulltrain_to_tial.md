# Boundary Spurious Composition

Protocol: HR boundary centers use an 8-neighbour, symmetry-aware 5 degree contrast rule. For each center, the clipped HR 3x3 window defines the allowed GT orientation composition; each SR pixel in the corresponding clipped 3x3 window is spurious if it is farther than 5 degrees from every HR orientation in that original GT window. Recall is group-level: HR-window orientations are clustered by the transitive closure of the 5 degree adjacency, and a GT group is recovered if any SR-window pixel matches any member of that group. Overlapping GT boundary windows are counted as separate observations.

## Ti64 full-train to Ti-Al zero-shot (D6h)

| method | valid | obs. | spurious | FP rate | precision | GT groups | recovered | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OCRP w5-local | 133 | 1326100 | 7046 | 0.005313 | 0.994687 | 300631 | 254682 | 0.847158 | 0.915014 |
| OCRP | 133 | 1326100 | 10474 | 0.007898 | 0.992102 | 300631 | 253999 | 0.844886 | 0.912595 |
| SAN | 133 | 1326100 | 60503 | 0.045625 | 0.954375 | 300631 | 256072 | 0.851782 | 0.900165 |
| Q-RBSA-adapted | 133 | 1326100 | 9161 | 0.006908 | 0.993092 | 300631 | 231191 | 0.769019 | 0.866809 |
| QEDSR | 133 | 1326100 | 65353 | 0.049282 | 0.950718 | 300631 | 231218 | 0.769109 | 0.850325 |
| EDSR | 133 | 1326100 | 121787 | 0.091838 | 0.908162 | 300631 | 226267 | 0.752640 | 0.823119 |
| Nearest | 133 | 1326100 | 18730 | 0.014124 | 0.985876 | 300631 | 210108 | 0.698890 | 0.817940 |
| Phase-kernel PS | 133 | 1326100 | 215602 | 0.162584 | 0.837416 | 300631 | 226289 | 0.752713 | 0.792809 |
| HAN | 133 | 1326100 | 374626 | 0.282502 | 0.717498 | 300631 | 211812 | 0.704558 | 0.710969 |
| Symm-SLERP | 133 | 1326100 | 676841 | 0.510400 | 0.489600 | 300631 | 131483 | 0.437357 | 0.462006 |
| RCAN | 133 | 1326100 | 766668 | 0.578137 | 0.421863 | 300631 | 149092 | 0.495930 | 0.455908 |
| SLERP | 133 | 1326100 | 754677 | 0.569095 | 0.430905 | 300631 | 118012 | 0.392548 | 0.410833 |
| Bicubic | 133 | 1326100 | 830163 | 0.626018 | 0.373982 | 300631 | 125944 | 0.418932 | 0.395183 |
| Atindama inpainting | 133 | 1326100 | 1087518 | 0.820087 | 0.179913 | 300631 | 112325 | 0.373631 | 0.242875 |
