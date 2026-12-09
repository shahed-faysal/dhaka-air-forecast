# Bangladesh Air Quality Forecast

A 72-hour PM2.5 forecast for Dhaka, Chattogram, Khulna and Rajshahi, with a live
dashboard that also shows where the model is wrong.

**[Open the live dashboard](https://dhaka-air-forecast-jtprpkq3hafadkfe5qjjrn.streamlit.app/)**

![Dashboard](docs/dashboard.jpg)

## Results

Tested on the newest 120 days (4 Aug 2026 to 2 Dec 2026), which the model never
saw in training. Numbers are average error in µg/m³ (lower is better).

| Hours ahead | Model | Baseline: same as now | Baseline: same hour yesterday |
|-------------|------:|----------------------:|------------------------------:|
| 1-3         |   3.9 |                   6.0 |                          14.6 |
| 4-12        |   9.5 |                  15.2 |                          14.6 |
| 13-24       |  12.1 |                  16.7 |                          14.7 |
| 25-48       |  13.8 |                  19.9 |                          19.5 |
| 49-72       |  15.7 |                  23.7 |                          23.1 |
| **All**     | **13.2** |              19.4 |                          19.1 |

The model's error is about 31% lower than the best simple baseline.

| City       | Model | Same as now | Same hour yesterday |
|------------|------:|------------:|--------------------:|
| Chattogram |   7.7 |         9.4 |                10.7 |
| Dhaka      |  14.4 |        22.2 |                20.8 |
| Khulna     |  13.4 |        19.3 |                19.6 |
| Rajshahi   |  17.2 |        26.9 |                25.2 |

## How it works

1. **Data** - hourly PM2.5, PM10, NO2, ozone and weather from the free
   [Open-Meteo](https://open-meteo.com) API, from August 2022 (about 38,000 hours
   per city).
2. **Features** - recent PM2.5 values and averages, the weather at the hour being
   forecast, and the time of day and year.
3. **Model** - LightGBM. There is one model for each horizon group (1-3, 4-12 and
   13-72 hours), because the next hour and the day after tomorrow behave very
   differently. Each group also has a low and a high model to give a likely range.
4. **Testing** - a strict time split. No training row has its answer inside the
   validation or test period.
5. **Dashboard** - Streamlit and Plotly. It gets the latest data and makes a
   fresh forecast when opened.

## Known limits

These are also shown in the dashboard's "Where it fails" tab.

- **Big spikes are under-predicted.** On the dirtiest hours (PM2.5 above 225) the
  forecast is far too low.
- **The likely range is too narrow.** It should hold the real value 80% of the
  time; in testing it did so 73% of the time.
- **Testing used real weather.** Live forecasts must use a weather forecast, so
  live accuracy will be somewhat worse than the table above.
- **The PM2.5 data is modelled, not measured.** It comes from the CAMS atmosphere
  model, not from ground sensors.
- **Short history.** Only four winters of data.

## Run it

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To rebuild everything from fresh data:

```
python -m src.fetch_data
python -m src.train
```

## Project layout

```
app.py                 dashboard
src/config.py          cities, settings, health categories
src/fetch_data.py      download from Open-Meteo
src/features.py        feature building (shared by training and live forecast)
src/train.py           training, testing, saving models
src/forecast.py        live 72-hour forecast
data/                  downloaded history and test predictions
models/                trained models and test metrics
.github/workflows/     weekly retrain job
```

## Ideas for next steps

- Compare with ground sensor data (for example the US Embassy monitor in Dhaka).
- Train with archived weather forecasts instead of real weather.
- Add brick kiln season and crop burning data to catch spikes better.
