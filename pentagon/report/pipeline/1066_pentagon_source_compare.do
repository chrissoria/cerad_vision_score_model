********************************************************************************
* 10/66 ALGORITHM BY PENTAGON SOURCE
* Reruns the 10/66 cognitive score and dementia classification three times, changing
* only where the pentagon point (cs_32) comes from:
*   field    the interviewer's original 0/1 score            (cs_32_old)
*   machine  PentagonScore's 0/1 score from the photo        (machine_pent_score)
*   current  the score the pipeline uses: Ty's re-scoring collapsed to 0/1, with the
*            interviewer's score as fallback                 (cs_32)
* Everything else is identical across the three runs, so any difference in cogscore or
* in a classification is due to the pentagon point alone.
*
* The swap is made only for participants who have BOTH an interviewer score and a
* machine score (pent_both == 1). Compare the runs on those participants.
*
* This is an assessment of the machine score. It does not change cog_algorithms.dta or
* any other pipeline output, and it is not called by CADAS_master.do. Run it after the
* master pipeline, once per country (DR and Cuba; there are no machine scores for PR):
*     do 1066_pentagon_source_compare.do 1      (1 = DR, 2 = Cuba)
* With no argument it uses the country in Read/CADAS_country_define.do.
*
* Output: pentagon_source_compare.dta in the country's _out folder, one row per pid.
*
* ORDER MATTERS. For Cuba, step 5 saves its logit coefficients to cuba_1066_logit.ster
* on every run, and DR's cadas_dem1066 is predicted from that file. The "current" run
* must therefore stay LAST, so the file is left holding the production coefficients.
* For the same reason, run the master pipeline for Cuba before DR.
********************************************************************************

args country_arg

clear all
set more off
capture log close

if "`country_arg'" != "" {
    global country = `country_arg'
}

*-------------------------------------------------------------------------------
* USER AND COUNTRY CONFIGURATION (same as 1066_master.do)
*-------------------------------------------------------------------------------

capture include "/Users/chrissoria/Documents/CADAS/Do/Read/CADAS_user_define.do"
capture include "C:\Users\Ty\Desktop\CADAS Data do files\CADAS_user_define.do"

if `"`user'"' == "Chris" {
    local path = "/Users/chrissoria/Documents/CADAS/Data"
    include "/Users/chrissoria/Documents/CADAS/Do/Read/CADAS_country_define.do"
    global script_path "/Users/chrissoria/Documents/CADAS/Do/3_Derived/cog_algorithms"
}
else if `"`user'"' == "Ty" {
    local path = "C:\Users\Ty\Desktop\Stata_CADAS\DATA"
    include "C:\Users\Ty\Desktop\CADAS Data do files\CADAS_country_define.do"
    global script_path "C:\Users\Ty\Desktop\CADAS Data do files\cog_algorithms"
}
global country = `country'

if `country' == 1 {
    global data_path "`path'/DR_out"
}
else if `country' == 2 {
    global data_path "`path'/CUBA_out"
}
else {
    display as error "No machine pentagon scores for this country; nothing to compare."
    exit
}
global cuba_path "`path'/CUBA_out"

cd "$data_path"

*-------------------------------------------------------------------------------
* ALGORITHM OPTIONS (keep identical to 1066_master.do)
*-------------------------------------------------------------------------------

global drop_missing_from_relscore "no"
global impute_recall "yes"
global use_strict_pentag "no"
global run_pre_prep "yes"
global recode_disability_to "zero"

*-------------------------------------------------------------------------------
* RUN THE ALGORITHM ONCE PER PENTAGON SOURCE
*-------------------------------------------------------------------------------

local keep_vars "cogscore count pentag dem1066_score dem1066 cadas_dem1066_score cadas_dem1066"

foreach source in field machine current {

    display _newline(2)
    display "================================================================================"
    display "PENTAGON SOURCE: `source'"
    display "================================================================================"

    quietly do "$script_path/1066_step0_data_load.do"

    * Participants with both an interviewer score and a machine score
    gen byte pent_both = inlist(cs_32_old, 0, 1) & inlist(machine_pent_score, 0, 1)
    gen byte pent_field = cs_32_old if pent_both == 1
    gen byte pent_machine = machine_pent_score if pent_both == 1
    gen byte pent_current = cs_32 if pent_both == 1 & inlist(cs_32, 0, 1)

    * The swap
    if "`source'" == "field" {
        replace cs_32 = cs_32_old if pent_both == 1
    }
    else if "`source'" == "machine" {
        replace cs_32 = machine_pent_score if pent_both == 1
    }

    quietly {
        do "$script_path/1066_step05_pre_prep_cog_vars.do"
        do "$script_path/1066_step1_cogscore_prep.do"
        do "$script_path/1066_step2_cogscore.do"
        do "$script_path/1066_step3_relscore_prep.do"
        do "$script_path/1066_step4_relscore.do"
        do "$script_path/1066_step5_classify.do"
    }

    keep pid pent_both pent_field pent_machine pent_current relscore recall `keep_vars'
    foreach v of local keep_vars {
        rename `v' `v'_`source'
    }
    tempfile run_`source'
    save `run_`source'', replace
}

*-------------------------------------------------------------------------------
* COMBINE
*-------------------------------------------------------------------------------

use `run_field', clear
merge 1:1 pid using `run_machine', nogenerate keepusing(*_machine)
merge 1:1 pid using `run_current', nogenerate keepusing(*_current)

gen cogscore_diff_machine_field = cogscore_machine - cogscore_field

label variable pent_both "Has both an interviewer and a machine pentagon score"
label variable pent_field "Pentagon point: interviewer (0/1)"
label variable pent_machine "Pentagon point: machine (0/1)"
label variable pent_current "Pentagon point: pipeline cs_32 (0/1)"
foreach source in field machine current {
    label variable cogscore_`source' "10/66 cogscore, pentagon from `source'"
    label variable count_`source' "10/66 count of 26 items, pentagon from `source'"
    label variable pentag_`source' "Pentagon item as scored in the algorithm, `source'"
    label variable dem1066_`source' "10/66 dementia, pentagon from `source'"
    label variable dem1066_score_`source' "10/66 dementia probability, pentagon from `source'"
    label variable cadas_dem1066_`source' "CADAS 10/66 dementia, pentagon from `source'"
    label variable cadas_dem1066_score_`source' "CADAS 10/66 dementia probability, pentagon from `source'"
}
label variable cogscore_diff_machine_field "cogscore: machine run minus interviewer run"

order pid pent_both pent_field pent_machine pent_current cogscore_* count_* pentag_* ///
      dem1066_field dem1066_machine dem1066_current ///
      cadas_dem1066_field cadas_dem1066_machine cadas_dem1066_current

save pentagon_source_compare.dta, replace

*-------------------------------------------------------------------------------
* SUMMARY (participants with both scores)
*-------------------------------------------------------------------------------

display _newline(2)
display "================================================================================"
display "MACHINE AGAINST INTERVIEWER PENTAGON POINT, participants with both scores"
display "================================================================================"

tab pent_field pent_machine if pent_both == 1
summarize cogscore_field cogscore_machine cogscore_current if pent_both == 1
tab cogscore_diff_machine_field if pent_both == 1
pwcorr cogscore_field cogscore_machine cogscore_current if pent_both == 1
tab dem1066_field dem1066_machine if pent_both == 1, missing
tab cadas_dem1066_field cadas_dem1066_machine if pent_both == 1, missing
tab cadas_dem1066_field cadas_dem1066_current if pent_both == 1, missing
