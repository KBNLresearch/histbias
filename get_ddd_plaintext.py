#!/usr/bin/env python3

import time

import requests
import xmltodict

from downloader import download_ocr

date_start = 1700
date_end = 1995

BASEURL = "https://jsru.kb.nl/sru/sru/?query="
POST_QUERY = 'type exact "artikel"'
DATE_QUERY = ' AND date within "01-01-%s 31-12-%s"'
POST_QUERY2 = "&x-collection=DDD_artikel&maximumRecords="
LOOP_QUERY = "&startRecord="

for date_wanted in range(date_start, date_end):
    try:
        url = BASEURL + POST_QUERY
        url += DATE_QUERY % (date_wanted, date_wanted) + POST_QUERY2 + "1"
        response = requests.get(url)
        nr_of_records = int(xmltodict.parse(response.content).get('srw:searchRetrieveResponse').get('srw:numberOfRecords'))

        for i in range(1, nr_of_records, 100):
            url = BASEURL + POST_QUERY + DATE_QUERY % (date_wanted, date_wanted) + POST_QUERY2 + "100" + LOOP_QUERY + str(i)
            response = requests.get(url)
            identifiers = xmltodict.parse(response.content)
            for record in identifiers.get('srw:searchRetrieveResponse').get('srw:records').get('srw:record'):
                url = record.get('srw:recordData').get('dc:identifier')
                print(record.get('srw:recordData').get('dc:identifier'))
                result = download_ocr.delay(str(date_wanted) + ".txt," + url)
                print(f"Task submitted for {url}, Task ID: {result.id}")
    except Exception:
        time.sleep(2)
