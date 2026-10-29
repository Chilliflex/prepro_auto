"""
PrePro Auto notebook bridge — example usage.

Install PrePro Auto first (`python -m pip install -e .` from the project root
for development). Run `python examples/notebook_example.py` from the project
root, or use the snippets inside a Jupyter notebook or IPython. It loads a DataFrame, opens the local
workbench with NO upload, lets you clean it in the UI, and pulls the result back.

    # 1. Load your data however you like
    import pandas as pd
    df = pd.read_csv("your_data.csv")

    # 2. Launch the local workbench — the DataFrame is already loaded, no upload
    import prepro_auto
    session = prepro_auto.launch(df)
    # -> prints a http://127.0.0.1:.../workbench?job=... link; click it

    # 3. Clean / profile / transform in the browser UI that opens...

    # 4. Pull the current (UI-edited) dataframe back into the notebook.
    #    This is always the live version — whatever you executed in the browser
    #    a second ago is already in it.
    df = session.current()
    print(df.shape)

    # 5. Do something custom in code, then push it back to the UI
    df["amount_per_item"] = df["amount"] / df["quantity"]
    session.update(df)
    # -> the open workbench tab notices within ~2s and refreshes the section
    #    you're looking at. No reload, no re-launch: one live dataset.

    # 6. Not sure which side is ahead? Ask.
    session.status()
    #    live version:   v3 · notebook_edit (13320 rows x 9 cols)
    #    open decisions: 2 awaiting review in the UI

Note: only EXECUTED work is in the data. If you approve decision cards in the
browser but don't click "Execute stage", they are not applied yet — current()
will tell you instead of silently returning the older frame.

Time-series workflow (renewables example)
-----------------------------------------
    session = prepro_auto.launch(df, dataset_type="time_series")
    # Clean tab now starts with Time Index (parse/sort/dedupe/grid) and ends
    # with Physics + Features. Review and execute each stage in the workbench.

    session.physics("wind", hub_height=120, rated_kw=2000, apply=True,
                    wind_speeds=[{"column": "ws10", "height_m": 10},
                                 {"column": "ws100", "height_m": 100}])
    session.farm([{"id": "T1", "latitude": 26.91, "longitude": 70.92,
                   "rated_kw": 2000}])
    session.weather("2024-01-01", "2024-03-31")      # archived FORECASTS (training)

    res = prepro_auto.train(session, "power_kw", forecast_horizon=16,
                            importance=True, clip_min=0, clip_max=2000)
    print(res.contract())                            # what the pkl requires, and why
    curve = prepro_auto.train_horizons(session.df, "power_kw",
                                       horizons=[1, 4, 16], time_column="ts")

    session.issue_forecasts([res.report.run_id])     # -> forecast store
    session.reconcile_forecasts()                    # when actuals arrive
    session.forecast_accuracy()                      # live skill vs persistence

    session.save_template({...})                     # the SLDC-shaped CSV
    frame, manifest = session.render_template("sldc")
"""

if __name__ == "__main__":
    import pandas as pd
    import prepro_auto

    # A tiny demo dataframe so the example runs standalone.
    df = pd.DataFrame({
        "bhk": ["2BHK", "3 bedroom", "4 bhk flat", "1 BHK"],
        "bath": [2, 6, 7, 1],
        "price": [50.0, 120.0, 200.0, 30.0],
    })
    session = prepro_auto.launch(df)
    print("Session:", session)
    print("Open the printed URL, clean the data, then call session.current().")
    # Keep the process alive so the server thread stays up when run as a script.
    input("Press Enter to stop the server and exit...")
