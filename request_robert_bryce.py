import requests
import json
import pandas as pd
'''
inputs: none
outputs: 
'''

BASE_URL = "https://www.robertbryce.com/rrdb"

PARAMS = {
    "db": "datacenter",
    "view": "table",
    "dcrSort": "date",
    "dcrOrder": "desc",
    "dcrRegion": "us",
}

HEADERS = {
    "rsc": "1",
}


def get_page(page):
    params = PARAMS.copy()
    params["page"] = page

    response = requests.get(
        BASE_URL,
        params=params,
        headers=HEADERS,
        timeout=30
    )

    response.raise_for_status()

    return response.text


def extract_docs(response_text):
    """
    Extract the JSON array between:

        {"rejections":{"docs":

    and:

        ,"hasNextPage":
    """

    start_marker = '{"rejections":{"docs":'
    end_marker = ',"hasNextPage":'

    start = response_text.find(start_marker)

    if start == -1:
        raise ValueError(
            "Could not find start of rejections data"
        )

    # Move past the marker so that we're positioned
    # at the beginning of the JSON array.
    start += len(start_marker)

    end = response_text.find(
        end_marker,
        start
    )

    if end == -1:
        raise ValueError(
            "Could not find end of rejections data"
        )

    json_text = response_text[start:end]

    # Convert the extracted JSON array into Python objects.
    return json.loads(json_text)


def main():

    all_records = []

    for page in range(1, 35):

        print(f"Downloading page {page}/34...")

        try:
            response_text = get_page(page)

            records = extract_docs(response_text)

            print(
                f"  Found {len(records)} records"
            )

            all_records.extend(records)

        except Exception as e:

            print(
                f"  ERROR on page {page}: {e}"
            )

    print()
    print(
        f"Total records collected: "
        f"{len(all_records)}"
    )

    # --------------------------------------------------
    # Save raw combined JSON
    # --------------------------------------------------

    with open(
        "raw-target-data/robert_bryce_datacenter.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_records,
            f,
            indent=2,
            ensure_ascii=False
        )


    print()
    print("Saved:")
    print("  robert_bryce_datacenter.json")

if __name__ == "__main__":
    main()