"""Long-running worker: daily ingest + predict, weekly retrain. Run with `fso worker`."""
import logging

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from fso import pipeline
from fso.config import settings

log = logging.getLogger("fso.scheduler")


def main() -> None:
    sched = BlockingScheduler(timezone="UTC")
    hour = settings.schedule_hour_utc
    # Daily: pull new data; re-predict if anything changed. Also again in the evening to catch late AMS reports.
    sched.add_job(pipeline.daily, CronTrigger(hour=f"{hour},{(hour + 8) % 24}", minute=0), id="daily",
                  max_instances=1, coalesce=True)
    sched.add_job(lambda: pipeline.daily(force_retrain=True),
                  CronTrigger(day_of_week=settings.retrain_weekday, hour=(hour + 2) % 24, minute=0),
                  id="weekly_retrain", max_instances=1, coalesce=True)
    log.info("scheduler started: %s", [j.id for j in sched.get_jobs()])
    sched.start()
