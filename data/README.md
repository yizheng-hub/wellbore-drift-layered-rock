# Input data

The default configuration calls the artificial example generator in src/drift/synthetic.py. It does not require a field dataset. To run on your own approved records, put prepared sections and curvature observations in data/sections.json and point a **local copy** of config/example.json to that file. See the root README for the schema. Clear the illustrative rankings unless you supply your own.

This directory is ignored except for this guide. Never commit original survey records, identifiers, locations, profiles or API logs.
