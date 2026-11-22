# Dataset statistics

seed=42; duplicates removed (pHash<= 2): 521; near-duplicate groups: 1263; min pHash distance across splits: 10 (> group threshold 8 => no near-duplicate leakage)

| split | images | pothole inst. | crack inst. | sources |
|---|---|---|---|---|
| train | 1257 | 553 | 1388 | {'pothole': 208, 'crack': 1049} |
| val | 293 | 91 | 329 | {'pothole': 43, 'crack': 250} |
| test | 243 | 114 | 241 | {'pothole': 44, 'crack': 199} |

Severity tertiles (damaged-area fraction of image, train split):

- pothole: low < 0.0047 <= medium < 0.0205 <= high (n=553, median mask/box fill 0.66)
- crack: low < 0.0071 <= medium < 0.0168 <= high (n=1388, median mask/box fill 0.10)
