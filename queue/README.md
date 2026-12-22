# Cloud Render Queue

Drop up to **4 unit folders** inside `queue/` and push to `main` (or trigger manually in GitHub Actions) to build all 9-asset syllabus-locked bundles in parallel:

```text
queue/
  {SEM}-{SUBJ}_U{N}/
    syllabus.txt   (required — official unit syllabus)
    material.pdf   (required — base lecture PPT/PDF notes)
    pyqs.pdf       (optional — past year question papers)
```

Example: `queue/SEM2-bio_U1/`
