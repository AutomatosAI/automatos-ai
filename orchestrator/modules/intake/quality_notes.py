"""The fixed sentences the intake wizard answers when a step fails.

A profile's ``quality_findings``, the wizard's progress events (message and ``meta["error"]``) and
the scan route's error detail are read by members and by Auto, so a failed step answers one of
these sentences in each; the error itself goes to the server log where the step fails.
"""

MAP_FAILED_NOTE = "The site map could not be read. Try the scan again."
PAGE_FAILED_NOTE = "this page could not be read"
PIPELINE_FAILED_NOTE = "The intake run stopped before it finished. Try the scrape again."
