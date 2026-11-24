def wind_rose_v2(direction, speed, *args, **kwargs):
    """
    Compatibility wrapper matching `WindRose_2.m` (2021-04-20) defaults and 5-tuple output:
    (figure_handle, count, speeds, directions, Table).
    Assumes `wind_rose` (from WindRose.m) is imported in scope.
    """
    opts = _parse_windrose_options(args, kwargs)
    opts.setdefault("freqround", 1)
    opts.setdefault("freqlabelangle", "none")  # empty [] in WindRose_2.m hides labels
    opts.setdefault("legendvariable", "W_S")

    fig, count, speeds, directions, table, _ = wind_rose(direction, speed, opts)
    return fig, count, speeds, directions, table