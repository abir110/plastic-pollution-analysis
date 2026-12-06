# The Plastic Age: 70 Years of Plastic, and the Next 20

An open-data project on how fast plastic production has grown, where plastic ends up, where ocean plastic comes from, and what the next 20 years could look like. The notebook explains everything as it goes, so you don't need a data background to follow it.

![Half of all plastic ever made was produced after 2006](figures/01_production_growth.png)

## Key findings

1. **Plastic is a recent problem.** Production grew from 2 Mt in 1950 to 460 Mt in 2019 (230x). **Half of all plastic ever made was produced after 2006.**
2. **Most plastic is never recycled.** In 2015, about 20% of plastic waste was recycled, 26% burned and 55% discarded.
3. **The biggest users are not the biggest leakers.** People in the US and Germany produce the most plastic waste each, but ocean plastic comes mostly from places with poor waste collection: the top 10 countries account for 83%, and just 50 rivers carry 27%.
4. **Forecast to 2045:** about 656 Mt a year (80% range 554–762). This is in line with the OECD to 2030 but more cautious after that (OECD baseline: 859 Mt). The model was backtested with 3% error on years it hadn't seen.
5. **The next 20 years** could produce 12–14 billion tonnes of new plastic, about as much as was made in the previous 75 years, with roughly 530–590 Mt leaking into nature.
6. **Plastic doesn't disappear, it breaks apart.** Even if pollution had stopped in 2020, floating ocean plastic would still grow 17% by 2045 as it breaks into microplastics.

![Forecast to 2045](figures/05_forecast_2045.png)

## What's inside

| Section | Question | Methods |
|---|---|---|
| 1 | How fast has production grown? | cumulative totals, rolling growth rates |
| 2 | Where does plastic end up? | fate shares over time |
| 3 | Where does ocean plastic come from? | comparing waste per person with ocean leakage across countries and rivers |
| 4 | How much plastic by 2045? | 4 competing models, backtesting, block bootstrap uncertainty, comparison with the OECD |
| 5 | How much more damage? | turning production into waste and leakage; ocean plastic scenarios |
| 6 | Is there good news? | OECD policy scenarios |

## Run it

```bash
pip install -r requirements.txt
cd notebooks && jupyter lab plastic_pollution.ipynb
```

## Data

All data is open, via [Our World in Data](https://ourworldindata.org/plastic-pollution): Geyer et al. (2017), Jambeck et al. (2015), Meijer et al. (2021), Lebreton et al. (2019), plus the OECD *Global Plastics Outlook* (2022). Full references are at the end of the notebook.
