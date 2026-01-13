import requests
import csv
import time

# --- CONFIGURATION ---
CITIES_TO_SCRAPE = {
    "New York": "USA",
    "London": "United Kingdom",
    "Berlin": "Germany",
    "Paris": "France",
    "Toronto": "Canada"
}

TARGET_PER_CITY = 100
CSV_FILENAME = "global_addresses_dataset.csv"

def get_city_addresses(city_name, country_name, target=100):
    url = "https://overpass-api.de/api/interpreter"
    
    # 2500 is the param denoting radius = 2.5km
    query = f"""
    [out:json][timeout:60];
    node["name"="{city_name}"]["place"~"city|town"]->.center;
    (
      node["addr:postcode"]["addr:street"](around.center:2500); 
      way["addr:postcode"]["addr:street"](around.center:2500);
    );
    out body {target + 20};
    """
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.post(url, data={'data': query}, timeout=70)
            
            if response.status_code == 504 or response.status_code == 429:
                print(f"   ⚠️ Server busy (Attempt {attempt+1}/{max_retries}). Waiting 15s...")
                time.sleep(15)
                continue
                
            response.raise_for_status()
            data = response.json()
            elements = data.get('elements', [])
            
            city_results = []
            seen_ids = set()

            for item in elements:
                if len(city_results) >= target:
                    break
                tags = item.get('tags', {})
                street, postcode = tags.get('addr:street'), tags.get('addr:postcode')
                
                if street and postcode:
                    addr_id = f"{street}-{tags.get('addr:housenumber', '')}-{postcode}".lower()
                    if addr_id not in seen_ids:
                        seen_ids.add(addr_id)
                        city_results.append({
                            'Street': street,
                            'House_Number': tags.get('addr:housenumber', 'N/A'),
                            'City': city_name,
                            'State': tags.get('addr:state', 'N/A'),
                            'Postcode': postcode,
                            'Country': country_name
                        })
            
            return city_results

        except Exception as e:
            print(f"   ❌ Attempt {attempt+1} failed: {e}")
            time.sleep(10)
            
    return []

def main():
    all_data = []
    print(f"🚀 Starting High-Reliability Collection...")
    
    for city, country in CITIES_TO_SCRAPE.items():
        print(f"📍 {city}, {country}...")
        city_data = get_city_addresses(city, country, TARGET_PER_CITY)
        
        if len(city_data) < TARGET_PER_CITY:
            print(f"   ⚠️ Only got {len(city_data)} addresses.")
        else:
            print(f"   ✅ Success: 100 addresses.")
            
        all_data.extend(city_data)
        time.sleep(5) # Cooldown between cities
    
    if all_data:
        headers = ['Street', 'House_Number', 'City', 'State', 'Postcode', 'Country']
        with open(CSV_FILENAME, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(all_data)
        print(f"\n--- ✅ COMPLETE: {len(all_data)} Records Saved ---")

if __name__ == "__main__":
    main()