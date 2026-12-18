# Compute the gallery while independent reference views are being prepared.
import runpy
# encode.py writes query vectors too; it will run again after reference preparation,
# reusing the checksum-verified gallery cache.
runpy.run_path('encode.py',run_name='__main__')
