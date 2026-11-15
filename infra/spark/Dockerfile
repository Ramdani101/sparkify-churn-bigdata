FROM apache/spark:3.5.1-python3

USER root
# numpy: wajib untuk pyspark.ml (MLlib) | pandas: toPandas() untuk tabel/grafik | pymongo: tulis/baca MongoDB
# Versi dipilih yang masih mendukung Python 3.8+ (versi Python di image ini)
RUN pip install --no-cache-dir numpy==1.24.4 pandas==2.0.3 pymongo==4.6.3 \
 && mkdir -p /opt/spark-events
