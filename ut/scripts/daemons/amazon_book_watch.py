# import os
# import sys
# log_filename = os.path.basename(sys.argv[0]).replace('.py', '.log')
# log_filepath = os.path.join(os.environ['DEFAULT_LOG_FOLDER'], log_filename)
# # log_filepath = os.path.join(os.environ['DEFAULT_LOG_FOLDER'], __name__.split('.')[-1])
# print ""
# print "-----------------------------------------------"
# print "LOG FILEPATH: %s" % log_filepath
# import logging
# logging.basicConfig(filename=log_filepath, filemode='w', level=logging.DEBUG, format='%(asctime)s %(message)s')

# # from ut.util.imports.ipython_utils import *
# from ut.dacc.mong.com import MongoStruct
# # import pandas as pd
from datetime import datetime

# from random import randint
import time

# import pymongo
from ut.webscrape.misc.amazon import AmazonBookWatch
import ut as ms
import ut.dacc.mong.util
from ut.serialize.amazon_sender import AmazonSender
import pandas as pd

frequency_in_hours = 1
time_of_day_to_send_email = 8

# Example only: to run this, use titles that are in AmazonBookWatch's watch_list
spec = {
    'Jane Example': {
        'title_country_list': [
            {'title': 'An Example Book', 'country': 'co.uk'},
            {'title': 'An Example Book', 'country': 'com'},
            {'title': 'Another Example Book', 'country': 'in'},
        ],
        'subscriber_emails': ['jane@example.com', 'thor@mscoms.com'],
    }
}

abw = AmazonBookWatch()
while True:
    info_list = abw.get_book_statuses()
    abw.db.insert(info_list)

    if datetime.now().hour == time_of_day_to_send_email:
        try:
            for author, ispec in spec.items():
                html = abw.mk_html_report(
                    title_country_list=ispec['title_country_list']
                )
                amazon_sender = AmazonSender(to_addresses=ispec['subscriber_emails'])
                amazon_sender.send_email(
                    subject=f"{author}'s Book Watch", html=html
                )
        except Exception as e:
            error_amazon_sender = AmazonSender(to_addresses='thor@mscoms.com')
            error_amazon_sender.send_email(subject='Woops', html=e.message)

    time.sleep(frequency_in_hours * 60 * 60)
