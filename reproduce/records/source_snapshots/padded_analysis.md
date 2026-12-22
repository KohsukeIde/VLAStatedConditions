# Length-matched instruction control (preregistered 2026-09-16)

Three arms on one fixed population: O the shipped instruction, R the repair, P the repair
padded back to the shipped length with neutral words. Every interval is a 95% t-interval
over the three replicate seeds, on the paired difference computed within a replicate.

## Per policy and suite

| policy | suite | O % | R % | P % | R-O | R-P (length) | P-O (content) | length share |
|---|---|---|---|---|---|---|---|---|
| smolvla | Object | 14.3 | 31.0 | 13.3 | +16.7 [+15.2, +18.1] | +17.7 [+14.8, +20.5] | -1.0 [-3.5, +1.5] | 106% |
| smolvla | Spatial | 17.0 | 39.0 | 13.3 | +22.0 [+7.1, +36.9] | +25.7 [+15.3, +36.0] | -3.7 [-9.4, +2.1] | 117% |
| smolvla | Goal | 1.7 | 34.0 | 5.0 | +32.3 [+30.9, +33.8] | +29.0 [+26.5, +31.5] | +3.3 [+1.9, +4.8] | 90% |
| smolvla | Long | 9.3 | 24.0 | 12.3 | +14.7 [+13.2, +16.1] | +11.7 [+4.1, +19.3] | +3.0 [-4.5, +10.5] | 80% |
| smolvla_plus | Object | 10.0 | 62.3 | 11.3 | +52.3 [+47.2, +57.5] | +51.0 [+46.7, +55.3] | +1.3 [-4.4, +7.1] | 97% |
| smolvla_plus | Spatial | 18.0 | 46.7 | 19.3 | +28.7 [+9.4, +48.0] | +27.3 [+17.3, +37.4] | +1.3 [-12.8, +15.5] | 95% |
| smolvla_plus | Goal | 7.7 | 34.3 | 7.7 | +26.7 [+25.2, +28.1] | +26.7 [+22.9, +30.5] | +0.0 [-4.3, +4.3] | 100% |
| smolvla_plus | Long | 13.3 | 51.3 | 16.3 | +38.0 [+33.7, +42.3] | +35.0 [+28.4, +41.6] | +3.0 [+0.5, +5.5] | 92% |

## Verdict by the preregistered rule

A component is *resolved* when its 95% replicate interval excludes zero. The rule fixed
before any cell ran reads: length alone if R-P is resolved and positive while P-O is
small; content if R-P covers zero while P-O carries the effect; both if both are resolved
with the same sign; uninformative if both intervals are wide enough to hold the whole
banked effect.

- smolvla on Object: banked effect +16.7, length +17.7 [+14.8, +20.5], content -1.0 [-3.5, +1.5] -- length alone
- smolvla on Spatial: banked effect +22.0, length +25.7 [+15.3, +36.0], content -3.7 [-9.4, +2.1] -- length alone
- smolvla on Goal: banked effect +32.3, length +29.0 [+26.5, +31.5], content +3.3 [+1.9, +4.8] -- both contribute
- smolvla on Long: banked effect +14.7, length +11.7 [+4.1, +19.3], content +3.0 [-4.5, +10.5] -- length alone
- smolvla_plus on Object: banked effect +52.3, length +51.0 [+46.7, +55.3], content +1.3 [-4.4, +7.1] -- length alone
- smolvla_plus on Spatial: banked effect +28.7, length +27.3 [+17.3, +37.4], content +1.3 [-12.8, +15.5] -- length alone
- smolvla_plus on Goal: banked effect +26.7, length +26.7 [+22.9, +30.5], content +0.0 [-4.3, +4.3] -- length alone
- smolvla_plus on Long: banked effect +38.0, length +35.0 [+28.4, +41.6], content +3.0 [+0.5, +5.5] -- both contribute

## What this does not settle

Filler changes word count and word identity together, and a tokenizer may split the
filler differently from the metadata. A null on R-P bounds the contribution of length at
matched word count, not at matched token count. No outcome here changes the instruction
effect itself, which is measured on the full population; this arm only attributes it.
