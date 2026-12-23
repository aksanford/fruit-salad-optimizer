"""Long-running worker: collect every morning, collect + predict every evening, retrain weekly. Run with `fso worker`."""
import logging

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from fso import pipeline
from fso.config import settings

log = logging.getLogger("fso.scheduler")


def main() -> None:
    sched = BlockingScheduler(timezone="UTC")
    hour = settings.schedule_hour_utc
    # Morning: collect new data. Evening, when most of the day's USDA reports are in: collect again and predict.
    sched.add_job(lambda: pipeline.daily(collect_only=True), CronTrigger(hour=hour, minute=0), id="morning_collect",
                  max_instances=1, coalesce=True)
    sched.add_job(pipeline.daily, CronTrigger(hour=(hour + 8) % 24, minute=0), id="evening_predict",
                  max_instances=1, coalesce=True)
    sched.add_job(lambda: pipeline.daily(force_retrain=True),
                  CronTrigger(day_of_week=settings.retrain_weekday, hour=(hour + 2) % 24, minute=0),
                  id="weekly_retrain", max_instances=1, coalesce=True)
    log.info("scheduler started: %s", [j.id for j in sched.get_jobs()])
    sched.start()
