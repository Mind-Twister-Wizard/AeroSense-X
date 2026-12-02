# Upload the repository

Create a new empty GitHub repository named `AeroSense-X`. Do not initialize it with a README, license or gitignore if using the commands below. Extract the ZIP, enter the `AeroSense-X_GitHub` directory and run:

```bash
git init
git add .
git commit -m "Publish AeroSense-X v1.1 project and experimental results"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/AeroSense-X.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your account handle. GitHub CLI authentication, Git Credential Manager or a configured SSH remote may be used. Do not put tokens in the repository. Review public visibility and ensure you have rights to share every file before pushing. The project has no assigned code license; choose one only after confirming ownership and permissions. Dataset licenses are separate.

Suggested repository description: Budget-aware spatiotemporal graph forecasting with selective recovery of missing air-quality sensor packets.

Suggested topics: `air-quality`, `graph-neural-networks`, `pytorch`, `time-series`, `active-feature-acquisition`, `uncertainty-quantification`, `decision-support`, `sensor-networks`, `reproducible-research`.

After upload, verify README images, relative links and CSVs. For a stable reference, create a release/tag such as `v1.1` after checking the repository. No public URL is claimed before upload.
