"""The fixed sentences the intake wizard stores in a profile's quality notes when a step fails.

A profile's ``quality_findings`` is read back by members over REST and by Auto, so a failed step
stores one of these sentences; the error itself goes to the server log where the step fails.
"""

MAP_FAILED_NOTE = "The site map could not be read. Try the scan again."
PAGE_FAILED_NOTE = "this page could not be read"
PIPELINE_FAILED_NOTE = "The intake run stopped before it finished. Try the scrape again."
