# Hornet detector: sound + image

Detects the invasive Asian hornet (*Vespa velutina*) from its wingbeat sound and from photos, and tests what happens when both are combined. Runs on a laptop CPU.

![Hornet, bee and background sounds](docs/sounds.png)

## Main results

| Model | Tested on | Asian hornets found | False alarms |
|---|---|---|---|
| Sound, whole spectrum | unseen months | 26/88 (30%) | 93/213 (44%) |
| **Sound, wingbeat only** | unseen months | **82/88 (93%)** | **17/213 (8%)** |
| **Image, MobileNetV3** | 297 unseen photos | **95/100 (95%)** | **14/197 (7%)** |

The image model reaches 92.3% accuracy over three classes (Asian hornet, European hornet, wasp).

## Finding 1: a 97% score that was not real

The first sound model found 97% of the hornets with a random train/test split. Tested on a month it had never heard, it found only 30%. It had probably learned the microphone and the place, not the insect.

The fix was to remove the smooth shape of the spectrum and keep two numbers: the strength of a hornet hum (95 to 135 Hz) and of a bee hum (190 to 260 Hz). In these recordings the average hornet peak is at 117 Hz and the bee peak at 219 Hz.

## Finding 2: averaging both sensors makes it worse

| Both sensors good | Asian hornets found | European hornet false alarms | Wasp/bee false alarms |
|---|---|---|---|
| Image only | 95.0% | 6.0% | 4.1% |
| Average of both | 98.5% | 71.2% | 2.4% |
| Both must agree | 88.5% | 5.6% | 0.3% |

There was no European hornet sound, so the test assumes the worst case: both hornet species sound the same. The camera then has to decide the species. Requiring both sensors to agree removes most wasp and bee false alarms, but misses more hornets.

## Limitations

- The sound and image pairs are **simulated**. They come from different sources and were not recorded together.
- The sound data is small: 301 one-second clips from one apiary.
- Three sound feature sets were compared on the same test months, so the 93% may be slightly optimistic.
- The sound model fails in loud hiss (1% of hornets found when the noise is 3 times as strong as the clip).
- Most of the photos are probably close-ups, not pictures from a camera at a hive.

**Next step:** record sound and video together at a hive, including European hornets.

## Run it

Python 3.11, tested on Windows 11.

```
pip install -r requirements.txt
python make_labels.py        # labels for the 301 sound clips
python plot_sounds.py        # spectrograms
python train_baseline.py     # whole-spectrum model, random and month split
python compare_features.py   # wingbeat features
python train_image.py        # image model
python fusion.py             # sound + image
```

Save the recordings in `data/audio/` under these names:

| File | Source |
|---|---|
| oct_1.wav | https://doi.org/10.6084/m9.figshare.24975117 |
| oct_2.wav | https://doi.org/10.6084/m9.figshare.24975174 |
| dec_1.wav | https://doi.org/10.6084/m9.figshare.24975180 |
| dec_2.wav | https://doi.org/10.6084/m9.figshare.24975195 |
| may_1.wav | https://doi.org/10.6084/m9.figshare.24975213 |

Unzip the photos into `data/images/`.

## Data and credits

No recordings or photos are included in this repository.

- Sound and label times: H. Hall, M. Bencsik, N. Capela, J. P. Sousa, D. C. de Graaf, "Remote and automated detection of Asian hornets (*Vespa velutina nigrithorax*) at an apiary, using spectral features of their hovering flight sounds", *Computers and Electronics in Agriculture* 235, 110307, 2025. Label times are from their [MATLAB code](https://github.com/HThomasntu/hornet_TDB_MLA_matlab) (MIT licence).
- Photos: [Hornet3000+](https://www.kaggle.com/datasets/marcoryvandijk/vespa-velutina-v-crabro-vespulina-vulgaris) by Marcory van Dijk, from Observation.org.