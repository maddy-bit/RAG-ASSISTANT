from prometheus_client import Counter,Gauge,Histogram,generate_latest

task_total=Counter("task_total","total task processed",labelnames=["status"])

active_tasks=Gauge("active_tasks","Number of active tasks")

task_duration_seconds=Histogram("task_duration_seconds","time spent proccessing a tasks in second")

if __name__=="__main__":
    for duration in  [1,2,3,4,5]:

        active_tasks.inc()
        try:
            if duration==3:
                raise ValueError("Task failed")
            task_total.labels(status="success").inc()
            
        except ValueError:
            task_total.labels(status="failed").inc()

        finally:
            task_duration_seconds.observe(duration)
            active_tasks.dec()
    print(generate_latest().decode("utf-8"))