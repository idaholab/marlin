cells: Newton iterations / tangent applications (= FFT pairs) to reach |G P|/|P| < 1e-08
FAIL: not converged within 30 Newton iterations, or stopped at a state rejected by the material model

### 2D smooth, n=63, 10% shear, stiff phase contrast sweep

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| contrast 10 | 5 / 124 | 5 / 76 | 5 / 46 | 3 / 46 | 5 / 46 |
| contrast 100 | 5 / 354 | 5 / 217 | 5 / 152 | 4 / 230 | 5 / 152 |
| contrast 1000 | 6 / 1305 | 6 / 800 | 6 / 682 | 5 / 1031 | 6 / 661 |
| contrast 10000 | 6 / 4083 | 6 / 2843 | 6 / 2375 | 6 / 4572 | 6 / 2225 |

### 2D inclusion, n=63, 10% shear, stiff phase contrast sweep

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| contrast 10 | 5 / 108 | 5 / 67 | 5 / 40 | 4 / 76 | 5 / 41 |
| contrast 100 | 5 / 260 | 5 / 163 | 6 / 137 | 4 / 153 | 5 / 95 |
| contrast 1000 | 6 / 830 | 6 / 516 | 6 / 382 | 5 / 488 | 6 / 181 |
| contrast 10000 | 7 / 2463 | 7 / 1665 | 7 / 1172 | 6 / 1560 | 7 / 236 |

### 2D random, n=63, 10% shear, stiff phase contrast sweep

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| contrast 10 | 5 / 119 | 5 / 79 | 5 / 52 | 4 / 80 | 5 / 52 |
| contrast 100 | 6 / 425 | 6 / 258 | 6 / 202 | 5 / 281 | 6 / 195 |
| contrast 1000 | 6 / 1102 | 6 / 695 | 7 / 715 | 6 / 838 | 8 / 590 |
| contrast 10000 | 9 / 4132 | 9 / 2523 | 9 / 2394 | 8 / 3183 | 10 / 886 |

### 2D soft inclusion, n=63, 10% shear

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| contrast 0.1 | 5 / 107 | 5 / 68 | 5 / 47 | 4 / 74 | 5 / 47 |
| contrast 0.01 | 12 / 1142 | 27 / 1912 | 11 / 626 | 11 / 799 | 5 / 124 |
| contrast 0.001 | 31 / 7770 FAIL | 27 / 4442 | 30 / 4563 | 30 / 4777 | 5 / 191 |
| contrast 0.0001 | 28 / 10374 | 18 / 5736 | 26 / 6375 | 26 / 7421 | 5 / 213 |

### 2D inclusion, Neo-Hookean phases, n=63, 10% shear

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| contrast 10000 | 7 / 2398 | 6 / 1245 | 10 / 1347 | 10 / 2124 | 7 / 209 |
| contrast 100 | 5 / 247 | 5 / 157 | 5 / 102 | 4 / 149 | 5 / 87 |
| contrast 0.01 | 7 / 3709 FAIL | 7 / 3568 FAIL | 10 / 466 | 10 / 550 | 5 / 104 |
| contrast 0.001 | 3 / 3998 FAIL | 3 / 3887 FAIL | 7 / 329 FAIL | 7 / 329 FAIL | 5 / 157 |
| contrast 0.0001 | 2 / 3044 FAIL | 2 / 3044 FAIL | 5 / 241 FAIL | 5 / 241 FAIL | 5 / 170 |

### 2D inclusion, contrast 10, n=63, approaching incompressibility

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| K/mu = 2 | 5 / 108 | 5 / 67 | 5 / 40 | 4 / 76 | 5 / 41 |
| K/mu = 20 | 5 / 146 | 5 / 93 | 5 / 56 | 4 / 77 | 5 / 56 |
| K/mu = 200 | 6 / 187 | 6 / 117 | 6 / 118 | 5 / 174 | 6 / 119 |
| K/mu = 2000 | 7 / 161 | 7 / 99 | 6 / 272 | 5 / 396 | 6 / 270 |

### 2D inclusion, contrast 100, resolution sweep; (mean P_xy)

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| n=31 | 5 / 232 (0.067835) | 5 / 156 (0.067835) | 6 / 131 (0.067835) | 4 / 122 (0.067835) | 5 / 89 (0.0677682) |
| n=63 | 5 / 260 (0.0679326) | 5 / 163 (0.0679326) | 6 / 137 (0.0679326) | 4 / 153 (0.0679326) | 5 / 95 (0.0678133) |
| n=127 | 5 / 258 (0.0677701) | 5 / 162 (0.0677701) | 6 / 142 (0.0677701) | 4 / 160 (0.0677701) | 5 / 95 (0.0677122) |
| n=255 | 5 / 266 (0.0677745) | 5 / 164 (0.0677745) | 6 / 144 (0.0677745) | 4 / 168 (0.0677745) | 6 / 126 (0.067742) |

### 2D smooth, contrast 10, odd vs even grids, tolerance 1e-10

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| n=31 | 6 / 151 | 6 / 91 | 6 / 56 | 4 / 1007 | 6 / 56 |
| n=32 | 31 / 24342 FAIL | 31 / 13006 FAIL | 6 / 56 | 4 / 1070 | 6 / 56 |
| n=63 | 6 / 155 | 6 / 93 | 6 / 57 | 4 / 3046 | 6 / 57 |
| n=64 | 6 / 156 | 6 / 93 | 6 / 57 | 4 / 3046 | 6 / 57 |

### 2D inclusion, contrast 100, n=63, load sweep (single step)

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| shear 0.01 | 5 / 260 | 5 / 167 | 5 / 94 | 3 / 112 | 5 / 70 |
| shear 0.1 | 5 / 260 | 5 / 163 | 6 / 137 | 4 / 153 | 5 / 95 |
| shear 0.3 | 6 / 351 | 6 / 214 | 6 / 184 | 5 / 271 | 6 / 173 |
| shear 0.5 | 6 / 367 | 6 / 231 | 7 / 294 | 6 / 375 | 7 / 286 |

### 3D, n=31, 10% shear

| case | as is | as is, x0=0 | PCG | PCG+EW | PCG rotated |
|---|---|---|---|---|---|
| smooth, contrast 10 | 5 / 124 | 5 / 77 | 4 / 37 | 3 / 47 | 4 / 37 |
| inclusion, contrast 100 | 5 / 301 | 5 / 186 | 5 / 115 | 4 / 165 | 5 / 105 |
| random, contrast 100 | 20 / 2702 | 26 / 3290 | 10 / 604 | 10 / 726 | 10 / 534 |
