# Australian Institute of Sport data contract

## Provenance

The file `ais.csv` is the public Australian Institute of Sport data distributed with the R package `DAAG` and mirrored by the Rdatasets project.

- Exact downloaded file: <https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/DAAG/ais.csv>
- Package documentation: <https://rdrr.io/cran/DAAG/man/ais.html>
- Independent R documentation: <https://search.r-project.org/CRAN/refmans/sn/html/ais.html>
- Study provenance: Telford, R. D., and Cunningham, R. B. (1991), “Sex, sport, and body-size dependency of hematology in highly trained athletes,” *Medicine and Science in Sports and Exercise*, 23(7), 788–794, <https://doi.org/10.1249/00005768-199107000-00004>.

The R documentation states that the data contain 202 athletes, comprising 100 female and 102 male athletes, and identifies lean body mass, height, and weight with their units.

## Frozen file contract

- file name: `ais.csv`;
- SHA-256: `be935334eb1ef053e155d888dc9d86134a6afab6f5a3db73ce783187b7d460f3`;
- rows: 202 observations plus one header row;
- row identifiers: the integers 1 through 202 in their downloaded order;
- sex counts: 100 `f` and 102 `m`;
- missing values in the three analysis variables: none.

No value, label, row, or column in the downloaded file has been edited. The analysis reads only `lbm`, `ht`, and `wt`. The columns `sex` and `sport` are retained for provenance and post-fit descriptive checks but are excluded from estimation and configuration selection. All other columns are excluded from this application.

## Units and scope

- `lbm`: lean body mass, kilograms;
- `ht`: height, centimetres;
- `wt`: weight, kilograms.

The observations describe high-performance athletes. They are not a representative sample of the general population. Redistribution here is solely for transparent reproduction of the scholarly analysis; users should also consult the source package and its terms.
