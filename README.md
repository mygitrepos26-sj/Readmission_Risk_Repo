# A Longitudinal Clinical Reasoning Framework for Hospital Readmission Prediction

This repository contains the source code and supplementary data files accompanying our paper:

**A Longitudinal Clinical Reasoning Framework for Hospital Readmission Prediction**

## Repository Contents

The repository provides the implementation of the proposed framework, along with the relevant scripts and derived cohort information used in our experiments.

## Data Availability

The experiments use data from the **MIMIC III database**. Due to the data access and sharing restrictions imposed by PhysioNet, the original clinical records cannot be publicly redistributed.

To facilitate reproducibility, we provide the derived cohort information containing:

- `SUBJECT_ID`: Patient identifier.
- `HADM_ID`: Hospital admission identifier.
- `LABEL`: Corresponding readmission prediction label.

Researchers can use these identifiers to retrieve the corresponding records from the official MIMIC database, subject to obtaining the required authorization through PhysioNet.
