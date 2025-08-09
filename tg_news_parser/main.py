import yaml
import pandas as pd
from loguru import logger
from datetime import datetime, timedelta
from telethon.sync import TelegramClient 
from telethon.tl.types import InputPeerEmpty
from telethon.tl.functions.messages import GetDialogsRequest



with open('creds.yml', 'r') as f:
    creds = yaml.safe_load(f)


client = TelegramClient(
    creds['phone_number'],
    creds['api_id'],
    creds['api_hash'],
)
channel_nm = '@tass_agency'


async def fetch_news(days=int(365 * 3.2)):
    await client.start()

    data = []
    count = 0

    offset_date_news = datetime.now() - timedelta(days=days)

    async for message in client.iter_messages(channel_nm, offset_date=offset_date_news, reverse=True):
        count += 1
        message_date = message.date
        message_text = message.text

        data.append([message_date, message_text])
        if count % 500 == 0:
            logger.info(f"Processed {count} messages so far...")
            logger.info(f"Last processed message date: {message.date}")

    logger.info(f"Finally processed {count} messages")
    logger.info(f"Finally last message date: {message.date}")

    await client.disconnect()
    return pd.DataFrame(data, columns=['news_dttm', 'news_text'])


def main():
    df = client.loop.run_until_complete(fetch_news())
    df.to_parquet('news_2022_2025.parquet', index=False)


if __name__ == '__main__':
    main()
    