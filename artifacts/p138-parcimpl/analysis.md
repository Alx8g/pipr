## Anchor

lean1m canonical encode: 111512 B sha256 `de753c7f7ce6c035c4cec670fc2d5d176584b342b8eca965ba97df0d5a0fd265`; expected match=True wall=59.96s user=31.67s rss=146.0MiB

## Encode core matrix

| input | chunk MiB | workers | canonical wall s | PARC wall s | wall speedup | canonical user s | PARC user s | instr ratio | canonical RSS MiB | PARC RSS MiB | payload inflation B | inflation % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lean10m | 1 | 4 | 480.34 | 106.41 | 4.51 | 317.42 | 264.41 | 0.9561 | 187.5 | 747.4 | 199590 | 23.892 |
| lean10m | 2 | 4 | 480.34 | 150.42 | 3.19 | 317.42 | 285.77 | 1.0048 | 187.5 | 641.8 | 125498 | 15.022 |
| lean10m | 4 | 4 | 480.34 | 174.72 | 2.75 | 317.42 | 298.16 | 1.0042 | 187.5 | 484.5 | 59821 | 7.161 |
| enwik10m | 1 | 4 | 443.75 | 153.83 | 2.88 | 353.99 | 336.13 | 1.0495 | 199.9 | 782.0 | 218262 | 10.501 |
| enwik10m | 2 | 4 | 443.75 | 143.63 | 3.09 | 353.99 | 345.03 | 1.0355 | 199.9 | 769.3 | 128296 | 6.172 |
| enwik10m | 4 | 4 | 443.75 | 155.46 | 2.85 | 353.99 | 336.07 | 1.0127 | 199.9 | 540.5 | 70670 | 3.400 |

## Decode core matrix

| input | chunk MiB | workers | canonical wall s | PARC wall s | wall speedup | canonical user s | PARC user s | instr ratio | canonical RSS MiB | PARC RSS MiB | payload inflation B | inflation % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lean10m | 1 | 4 | 343.89 | 105.45 | 3.26 | 301.39 | 264.14 | 0.9677 | 187.4 | 669.1 | 199590 | 23.892 |
| lean10m | 2 | 4 | 343.89 | 151.82 | 2.27 | 301.39 | 286.33 | 1.0165 | 187.4 | 675.4 | 125498 | 15.022 |
| lean10m | 4 | 4 | 343.89 | 167.96 | 2.05 | 301.39 | 298.41 | 1.0156 | 187.4 | 482.1 | 59821 | 7.161 |
| enwik10m | 1 | 4 | 453.38 | 128.49 | 3.53 | 363.67 | 334.74 | 1.0487 | 199.4 | 765.2 | 218262 | 10.501 |
| enwik10m | 2 | 4 | 453.38 | 150.08 | 3.02 | 363.67 | 344.97 | 1.0391 | 199.4 | 770.7 | 128296 | 6.172 |
| enwik10m | 4 | 4 | 453.38 | 152.03 | 2.98 | 363.67 | 335.48 | 1.0166 | 199.4 | 542.6 | 70670 | 3.400 |

## Worker scaling, lean1m with four 256 KiB chunks

| input | phase | workers | wall s | user s | instructions | RSS MiB | cmp |
|---|---:|---:|---:|---:|---:|---:|---|
| lean1m | encode | 1 | 21.57 | 21.11 | 140037452536 | 197.1 |  |
| lean1m | encode | 2 | 11.70 | 22.14 | 140263310034 | 315.6 |  |
| lean1m | encode | 4 | 8.46 | 24.24 | 140851558255 | 561.3 |  |
| lean1m | decode | 1 | 21.75 | 21.26 | 140984217913 | 225.0 | True |
| lean1m | decode | 2 | 11.77 | 22.25 | 141201676378 | 365.0 | True |
| lean1m | decode | 4 | 7.29 | 23.96 | 141545316083 | 561.3 | True |

## Completed phases

| key | phase | wall | user | RSS MiB | bytes | cmp |
|---|---:|---:|---:|---:|---:|---|
| anchor-lean1m-canonical | decode | 68.21 | 32.29 | 146.2 | 1048576 | True |
| anchor-lean1m-canonical | encode | 59.96 | 31.67 | 146.0 | 111512 |  |
| enwik10m-canonical | decode | 453.38 | 363.67 | 199.4 | 10000000 | True |
| enwik10m-canonical | encode | 443.75 | 353.99 | 199.9 | 2078573 |  |
| enwik10m-parc-c1048576-w4 | decode | 128.49 | 334.74 | 765.2 | 10000000 | True |
| enwik10m-parc-c1048576-w4 | encode | 153.83 | 336.13 | 782.0 | 2297123 |  |
| enwik10m-parc-c2097152-w4 | decode | 150.08 | 344.97 | 770.7 | 10000000 | True |
| enwik10m-parc-c2097152-w4 | encode | 143.63 | 345.03 | 769.3 | 2207037 |  |
| enwik10m-parc-c4194304-w4 | decode | 152.03 | 335.48 | 542.6 | 10000000 | True |
| enwik10m-parc-c4194304-w4 | encode | 155.46 | 336.07 | 540.5 | 2149363 |  |
| harness | complete |  |  |  |  |  |
| lean10m-canonical | decode | 343.89 | 301.39 | 187.4 | 10485760 | True |
| lean10m-canonical | encode | 480.34 | 317.42 | 187.5 | 835418 |  |
| lean10m-parc-c1048576-w4 | decode | 105.45 | 264.14 | 669.1 | 10485760 | True |
| lean10m-parc-c1048576-w4 | encode | 106.41 | 264.41 | 747.4 | 1035296 |  |
| lean10m-parc-c2097152-w4 | decode | 151.82 | 286.33 | 675.4 | 10485760 | True |
| lean10m-parc-c2097152-w4 | encode | 150.42 | 285.77 | 641.8 | 961084 |  |
| lean10m-parc-c4194304-w4 | decode | 167.96 | 298.41 | 482.1 | 10485760 | True |
| lean10m-parc-c4194304-w4 | encode | 174.72 | 298.16 | 484.5 | 895359 |  |
| lean1m-scale-c262144-w1 | decode | 21.75 | 21.26 | 225.0 | 1048576 | True |
| lean1m-scale-c262144-w1 | encode | 21.57 | 21.11 | 197.1 | 129550 |  |
| lean1m-scale-c262144-w2 | decode | 11.77 | 22.25 | 365.0 | 1048576 | True |
| lean1m-scale-c262144-w2 | encode | 11.70 | 22.14 | 315.6 | 129550 |  |
| lean1m-scale-c262144-w4 | decode | 7.29 | 23.96 | 561.3 | 1048576 | True |
| lean1m-scale-c262144-w4 | encode | 8.46 | 24.24 | 561.3 | 129550 |  |
