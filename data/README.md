# Dataset Schema

The full corpus (`final_dataset.csv`) contains **311 labeled records** (**161 Genuine**, **150 Fake**) scraped from official Indian government scheme repositories (IBEF, GovtSchemes.in) and scam-pattern collections.

## Columns

| Column | Description |
| :--- | :--- |
| `scheme_name` | Lower-cased canonical scheme name (de-duplicated) |
| `launch_year` | Extracted launch year (nullable) |
| `end_year` | Extracted end year (nullable) |
| `description` | Official or fabricated scheme description text |
| `title` | Portal listing title |
| `url` | Source URL (empty for fabricated scam records) |
| `Label` | `Genuine` or `Fake` |
| `text` | Derived field: `scheme_name + ". " + title + ". " + description` |

`sample_schemes.csv` provides 13 grounded sample records so the CLI, Streamlit app, and test suite run out of the box. Place your full 311-record file at `data/final_dataset.csv` to reproduce the full benchmark.
