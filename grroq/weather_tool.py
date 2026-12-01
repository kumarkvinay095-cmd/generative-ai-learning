import requests


WEATHER_API_KEY = "7118557bc9a38fa3bda8362d714c2de1"


def get_weather(city):

    try:

        url = "https://api.openweathermap.org/data/2.5/weather"

        params = {
            "q": city,
            "appid": WEATHER_API_KEY,
            "units": "metric"
        }

        response = requests.get(
            url,
            params=params,
            timeout=5
        )

        # City not found
        if response.status_code == 404:
            return {
                "error": "City not found. Please check the city name."
            }

        # Invalid API key
        if response.status_code == 401:
            return {
                "error": "Invalid Weather API Key."
            }

        # Other API errors
        response.raise_for_status()

        data = response.json()

        return {
            "city": data["name"],
            "temperature": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "weather": data["weather"][0]["description"],
            "wind_speed": data["wind"]["speed"]
        }

    except requests.exceptions.Timeout:

        return {
            "error": "Weather API request timed out."
        }

    except requests.exceptions.ConnectionError:

        return {
            "error": "Unable to connect to Weather API."
        }

    except Exception as e:

        return {
            "error": str(e)
        }


if __name__ == "__main__":

    while True:

        city = input("Enter City (exit to quit): ")

        if city.lower() == "exit":
            break

        print(get_weather(city))