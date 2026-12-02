# Data and provenance

The project uses public observations from [UCI 501](https://doi.org/10.24432/C5RK5G) (Beijing Multi-Site Air Quality) and [UCI 394](https://doi.org/10.24432/C52K58) (PM2.5 Data of Five Chinese Cities). Refer to the original dataset landing pages for creators, citations and terms. Both datasets list CC BY 4.0. Raw data are not redistributed here. The downloader supports UCI and Kaggle mirrors; see the README for local-file options.

- Beijing: 12 stations, 35,064 hourly timestamps, 420,768 station-hour records; March 2013–February 2017. 13 input features (including wind direction sine/cosine) plus 4 calendar features.
- External: four non-Beijing cities, three PM2.5 station columns per city, 2014–2015 evaluation, seven compatible features; missing incompatible variables remain masked. City-level weather is repeated across sites. No external training.
- Source file hashes, station order, train-only scaling and correlation graph are checked before reusing reference weights. The manifest retains original hashes; the workstation source path has been redacted.
- Natural missingness is not filled with fabricated observations. Recoverability is a simulated attribute and only observed historical measurements may be revealed.

[Recorded manifest](../results/manifest.json) · [External schema](../results/external_manifest.json) · [Original reference manifest](../reference/manifest.json)
