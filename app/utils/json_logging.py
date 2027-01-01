import json
import logging 
from datetime import datetime,timezone 

class JSONFormatter(logging.Formatter):
    def format(self,record):
        log_data={
            "timestamp":datetime.fromtimestamp(record.created,tz=timezone.utc).isoformat(),
            "level":record.levelname,
            "logger":record.name,
            "message":record.getMessage()
        }
        standard_fields=set(logging.makeLogRecord({}).__dict__.keys())
        for key,value in record.__dict__.items():
            if key not in standard_fields and key not in {"message","asctime"}:
                log_data[key]=value
            if record.exc_info:
                log_data["exception"] = self.formatException(
                record.exc_info
            )

        return json.dumps(log_data, default=str)