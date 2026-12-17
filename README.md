# AirAlert: Smog and Air-Quality Early-Warning System

Programming for Artificial Intelligence, BS (AI) 5C, Group 05 (roll numbers 80, 139, 48).

Online: https://airalert-alpha.vercel.app

AirAlert reads daily air readings for Lahore and Faisalabad, cleans them, and uses today's readings
to predict whether **tomorrow** will be Alert (A) or Normal (N). It then ranks days and cities by risk.

> **The air data is modelled, not measured.** The values come from computer models (Copernicus CAMS and
> weather models) through Open-Meteo. They are not ground station readings and can differ from them.
> This is about the dataset used by `run_pipeline.py` and the Dataset page. The Live page uses **measured** PM2.5, and the Dataset page shows it in the details of a day,
> because we found that the modelled values are far too low in winter (see "The 7-day forecast").

## The project in short

1. **Get the data**: `download_dataset.py` downloaded daily PM2.5, wind and humidity for Lahore and Faisalabad (done once, file already included).
2. **Read and clean it**: `file_loaders.py` reads the file, `air_classes.py` checks each value, `data_cleaning.py` removes bad rows and fills gaps.
3. **Predict tomorrow**: `alert_models.py` tries check_air(), two simple rules and two ML models, and keeps the best one.
4. **Show the results**: `make_plots.py` draws six graphs and `run_pipeline.py` writes the report into `1_code/outputs/`.
5. **Website**: `app.py` opens two pages. *Live weather* shows smog now and a 7-day smog forecast (`week_forecast.py`,
   which learns from real sensor readings downloaded by `sensor_pm25.py`). *Dataset* lets you open any day of the data.

## Folders

| Folder | What is inside |
|---|---|
| `1_code/` | all the code, the data, the outputs and the website files (everything needed to run the project) |
| `2_ccp_report/` | the CCP report (Word and PDF) and the CCP test cases |
| `3_flowcharts_and_diagrams/` | `flowcharts/` (pipeline, validation), `class_diagram/`, `charts/`; `.mmd` is the Mermaid source of each picture |
| `4_brand_assets/` | `logo/`: our logo in colour, black-and-white and SVG |

## Setup and run

In the Anaconda terminal or the VS Code terminal:

```
cd 1_code
pip install -r requirements.txt
python test_ccp_cases.py   # checks the code against the CCP hand calculations
python run_pipeline.py     # runs everything and fills the outputs folder
streamlit run app.py --server.address localhost   # opens the web page at http://localhost:8501
```

On the Mac with Anaconda in `/opt/anaconda3`, you can double-click `start_airalert.command` instead.

The web app has two pages:

- **Live weather** needs internet. It shows the weather now, the smog now (measured by about 13 sensors in Lahore and
  8 in Faisalabad) and the smog of the next 7 days. Press a day to see its chance, its amount and the reasons. Press an
  area to see its last 24 hours. The page looks for new values every 5 minutes, and the background follows the real
  weather, smoke and time of day. Without a key, the weather now is the measured report (METAR) of the city's airport.
- **Dataset** works without internet. Choose the city and the day, month and year. The page shows the readings of that
  day, our prediction for the next day, what really happened, and how it was calculated. Click a bar, a point or a table
  row to open the day behind it. The two pictures (correlation, distributions) summarise all days and cannot be clicked.

### Optional: Google Weather

With a key, the temperature, humidity, wind and daily weather come from Google. The sky, rain, smoke and visibility
stay as the airport measured them: on 16 December 2026 Google said light rain in Lahore while the airport had none. The Maps Demo Key is free, needs no card and
allows 100 requests a day. It needs a personal Gmail account, not a university or company account.

1. Get the key at https://developers.google.com/maps/documentation/weather/demo-key
2. Make the file `1_code/.streamlit/secrets.toml` with one line: `GOOGLE_WEATHER_KEY = "your key"`
3. Start the app again. The top line then says "Google Weather".

Never share this file: delete it before you zip the project. If the key fails or the 100 requests are used, the page says
so and uses the airport report. Google's terms do not allow a copy of Google's own weather service, so use it only
for this smog project.

Started this way, the web page runs only on your own laptop. Press Ctrl+C in the terminal to stop it.

### Put it online (Vercel)

Vercel runs the app as a container built from `Dockerfile.vercel`. `.vercelignore` keeps the key out of the upload.
It needs Node.js and a free Vercel account. Run the commands inside `1_code`.

```
cd 1_code
npx vercel login
npx vercel link
npx vercel env add GOOGLE_WEATHER_KEY production    # paste the key when it asks
npx vercel --prod
```

On the free plan Vercel closes a connection after 5 minutes; the page then connects again by itself.
The city and day are kept in the page address, so they are not lost. All visitors share the 100 Google requests a day.

Later we plan to host it on Cloudflare as well; for now Vercel is the only online version.

`python download_dataset.py` downloads the data again. It is needed only once, and the downloaded files
are already included, so `run_pipeline.py` works without internet.

In Jupyter, start the notebook in `1_code` and run `%run run_pipeline.py`.

`python sensor_pm25.py` downloads the measured PM2.5 again (about 2 minutes) and `python week_forecast.py` prints the test
of the 7-day forecast.

## Code files and owners

All in `1_code/`.

| File | What it does | Owner (proposed, edit to match who did the work) |
|---|---|---|
| `air_classes.py` | AirReading, AlertRecord and Station classes | Roll 80 |
| `file_loaders.py` | DataLoader, CSVLoader, JSONLoader | Roll 80 |
| `download_dataset.py` | downloads the data and makes the daily CSV | Roll 139 |
| `data_cleaning.py` | validation, duplicates, median filling, summaries | Roll 139 |
| `make_plots.py` | six plots | Roll 139 |
| `alert_models.py` | check_air(), two rules, the ML models and their comparison | Roll 48 |
| `test_ccp_cases.py` | tests against the CCP hand calculations and boundary cases | Roll 48 |
| `run_pipeline.py` | runs the full pipeline | Roll 48 |
| `app.py` | starts the web app and its two pages | Roll 48 |
| `week_forecast.py` | chance of smog and amount of PM2.5 for the next 7 days | Roll 48 |
| `page_live_weather.py` | page 1: weather now and smog for the next 7 days | Roll 48 |
| `page_dataset.py` | page 2: any day of the dataset, clickable plots and tables, prediction form | Roll 48 |
| `live_weather_api.py` | gets the weather now (airports or Google) and the forecast (Open-Meteo or Google) | Roll 139 |
| `sensor_pm25.py` | gets PM2.5 measured by real sensors, makes `data/measured_daily.csv` | Roll 139 |
| `web/style.css` | weather theme, colours and animations for the web page | Roll 48 |
| `web/logo.svg`, `web/logo.png` | our logo: sun, cloud and smog | Roll 48 |
| `Dockerfile.vercel`, `.vercelignore` | put the app online on Vercel | Roll 48 |

## Outputs

| File in `outputs/` | Content |
|---|---|
| `cleaned_dataset.csv` | cleaned daily readings |
| `air_alert_report.csv` | test days ranked by predicted risk for tomorrow, with each city's rank |
| `model_comparison.csv` | accuracy and both error types for every method |
| `summary.json` | medians and averages per label, city and month |
| `plots/` | six plots, each with its interpretation |
| `error_log.txt` | removed, skipped and filled records |

## Dataset

**Open-Meteo Air Quality API and Historical Weather API**, hourly data for two cities.

- Air quality: https://open-meteo.com/en/docs/air-quality-api (PM2.5, PM10, NO2)
- Weather: https://open-meteo.com/en/docs/historical-weather-api (wind speed at 10 m, humidity at 2 m)
- Licence: CC BY 4.0, https://open-meteo.com/en/licence
- Credit: [Weather data by Open-Meteo.com](https://open-meteo.com/). Air quality from the Copernicus
  Atmosphere Monitoring Service (CAMS) global forecasts. We changed the data by averaging it per day.
- Citation: Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo. https://doi.org/10.5281/ZENODO.7970649
- Places: Lahore (31.5204, 74.3587) and Faisalabad (31.4504, 73.1350)
- Period: 5 August 2022 (the first full day with PM2.5) to 30 November 2026, Asia/Karachi time
- Size: 37,896 hours per city, averaged to 3,158 daily rows (1,579 days x 2 cities)
- Detail: the global air model has a grid of about 45 km and 3-hourly steps, so it shows the general
  air of each city, not of one street.

### Data quality

| Check | Result |
|---|---|
| Faulty hours | 60 in each city, 13 Dec 2022 17:00 to 16 Dec 2022 04:00: PM2.5 stays below 1 and NO2 is exactly 0, then both jump back. This is a fault in the source, not clean air, so we treat these hours as missing |
| Days left without PM2.5 | 6 (13, 14 and 15 Dec 2022 in both cities), because a daily mean needs at least 18 of 24 hours. Filled with the median, 58.05 |
| Empty hours | 0 |
| Duplicate hours | 0 |
| Invalid values | 2 negative NO2 hours in Faisalabad, left out of the daily mean |

We added no fake errors. The data has no duplicates or out-of-range daily values, so, as the assignment
allows, those cleaning steps are demonstrated on the CCP sample: D11 is removed (-999), the second D04 is removed (duplicate), and
D03 and D10 are filled with the median.

### How the columns map to the design

| Design field | Open-Meteo variable |
|---|---|
| `id` | city name + date |
| `station` | city (each city is treated as one station) |
| `pm25` | daily mean of `pm2_5` (µg/m³) |
| `wind_speed` | daily mean of `wind_speed_10m` (km/h) |
| `humidity` | daily mean of `relative_humidity_2m` (%) |

PM10 and NO2 are kept in `data/pakistan_daily.csv`, but the models use only the three features in the CCP design.

## Target

- `label`: **Alert (A) if the daily mean PM2.5 is above 150 µg/m³, otherwise Normal (N).** The limit is
  the same as Rule 1 in the CCP.
- `tomorrow`: the label of the next day in the same city. **This is what the models predict.**
  Predicting today's label would only copy the PM2.5 > 150 rule and would not be an early warning.

| City-days with a known tomorrow | Alert | Normal | Dates |
|---|---|---|---|
| Training (oldest 80 %) | 240 | 2,280 | 5 Aug 2022 to 18 Jan 2026 |
| Testing (newest 20 %) | 33 | 597 | 19 Jan 2026 to 29 Nov 2026 |

## Results on the test days

| Method | Accuracy | Missed smog days | False alerts | Cost |
|---|---|---|---|---|
| Rule 1 (PM2.5 > 150) | 96.5 % | 11 | 11 | 44 |
| Rule 2 (wind < 6) | 51.0 % | 1 | 308 | 311 |
| check_air() = ALERT | 95.9 % | 10 | 16 | 46 |
| **Logistic regression** | 94.0 % | 5 | 33 | 48 |
| Decision tree | 93.2 % | 4 | 39 | 51 |

Cost = 3 x missed smog days + false alerts. The 3 is our own assumption.

**Selected model: logistic regression.** It has the lower cost of the two trained models, and this
matches the CCP, where it was also chosen because it misses few smog days.

**Rule 1 is a strong rival, and we say so openly.** It has the best accuracy and a slightly lower cost
(44 against 48), because smog usually lasts several days. But it misses 11 of the 33 smog days, while
logistic regression misses 5. Logistic regression becomes the better choice when one missed smog day
is worth about 4 or more false alerts. The decision tree becomes better than logistic regression only above 6.

Always saying "Normal" would score 94.8 % accuracy and miss every smog day, so accuracy alone is
not a good way to choose.

## The 7-day forecast in the web app

**Why it does not use the modelled PM2.5 alone.** We compared it with the US Consulate's monitor in Lahore on 617 days
(September 2022 to March 2025). The monitor measured 224 smog days and the modelled data showed only 59 of them. The winter
mean was 245 µg/m³ measured and 114 modelled. So results on our dataset describe the modelled air, not the real air.

**What it does.** `week_forecast.py` learns from days measured by AirGradient sensors in both cities (562 days in Lahore, 500
in Faisalabad, from May 2025). The value of a city is the middle (median) of its sensors, and at least 3 must work.
For each number of days ahead there is a linear regression for the amount and a logistic regression for the chance.
Inputs: measured PM2.5 of the last 24 hours, modelled PM2.5 of today and of that day, and that day's wind and humidity.
The PM2.5 forecast ends after some days. Later days use the same models without it.

**The answer.** Chance 50 % or more = "Smog", 25 % or more = "Smog possible". The 25 % comes from our cost rule: one
missed smog day costs as much as 3 false warnings.

Test on the newest 20 % of days (from 25 August 2026, 46 smog days). "Before" is the modelled PM2.5 alone:

| Days ahead | Mean error | Before | Error in Nov-Dec | Before | Missed smog days | Before | False warnings | Before |
|---|---|---|---|---|---|---|---|---|
| 1 | 22 | 41 | 37 | 62 | 1 | 24 | 22 | 13 |
| 4 | 27 | 41 | 43 | 62 | 5 | 24 | 31 | 13 |
| 7 | 26 | 41 | 40 | 61 | 6 | 24 | 39 | 13 |

Errors are in µg/m³. Missed days and false warnings count "Smog possible" as a warning. In this test the model knew the
whole day of measurements and the saved weather and PM2.5 values of the coming days. In real use these are forecasts, so
expect larger errors, mostly for the later days.

Sources: [AirGradient](https://www.airgradient.com/map/) sensors, licensed under CC BY-SA 4.0 (`data/measured_daily.csv`
contains daily values made from them, so the same licence applies to the file); US Consulate Lahore through the
[OpenAQ](https://openaq.org/) archive.

## Changes from the CCP design

| Change | Reason |
|---|---|
| The models predict tomorrow's label | an early warning must come before the smog |
| 80/20 split is by date, not random | a random split would let the model learn from days next to the test days |
| `class_weight="balanced"` in both models | only 8.7 % of days are Alert, and this gives them more weight |
| Each city is one station | the data has one series per city |
| Extra web app (`app.py`, `page_live_weather.py`, `page_dataset.py`, `sensor_pm25.py`, `live_weather_api.py`, `week_forecast.py`) | makes the results easier to show and uses the model on today's weather |
| Extra file `download_dataset.py` | keeps all downloading code in one place |
| `check_air()` ADVISORY counts as Normal in the comparison | the target has only two classes |

## Limits

- The AirGradient sensors are small low-cost sensors. A comparison through a third sensor suggests that their corrected
  values are still lower than the US Consulate's monitor would show, so real smog can be worse than the page says.
- Smog changes during the day: it is worst at night and in the morning. "Now" can be 100 when the last 24 hours were 200.
- The airport and Google can differ by some degrees, because they describe different places and Google's value is
  an estimate for the point we ask about.
- Forecast rain below 0.5 mm is ignored. On 12 to 16 December 2026 the forecast model reported rain in 2 hours,
  but the 200 airport reports we compared had none.
- The forecast is weak at fog: in the same reports it found only 1 of 27 fog hours.
- Modelled data, see the note at the top. Test on ground station readings before real use.
- Only 33 test days are Alert, so a few days more or less would change the results.
- The six filled days are in December, when PM2.5 is usually higher than the yearly median of 58.
  The median is simple and safe, but probably too low for those days.
- Because of the balanced class weights, `risk` is a score for ranking, not an exact probability.
