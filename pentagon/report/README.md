# Pentagon report

`machine_pent_report.qmd` is a copy of the report source kept here for version control.
The working copy, and the rendered HTML, live in `~/Documents/CADAS/pentagon_report/`.
The CADAS folder has no version control, so copy the file here again after editing it.

It reads the CADAS pipeline output and scoring sheets by absolute path, so it renders
only on a machine with that data:

```bash
quarto render machine_pent_report.qmd
```

No participant data is stored in this folder; render the report in the CADAS folder.

Section 8 reads `pentagon_source_compare.dta`, written by
`pipeline/1066_pentagon_source_compare.do`. That file is a copy; the working one is in
`~/Documents/CADAS/Do/3_Derived/cog_algorithms/`. Run it after the master pipeline, once
per country (`do 1066_pentagon_source_compare.do 1` for DR, `2` for Cuba).
