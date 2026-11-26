
import mysql.connector
from mysql.connector import Error
from getpass import getpass


def get_connection():
    password = getpass("Enter MySQL app password: ")

    return mysql.connector.connect(
        host="127.0.0.1",
        port=3306,
        user="procureguard_app",
        password=password,
        database="procureguard"
    )


def main():
    connection = None
    cursor = None

    try:
        connection = get_connection()

        if connection.is_connected():
            print("MySQL Connected Successfully!")

            cursor = connection.cursor()

            cursor.execute("SELECT DATABASE()")
            database = cursor.fetchone()[0]

            print("Connected Database:", database)

            cursor.execute("SHOW TABLES")

            print("\nAvailable Tables:")

            for table in cursor.fetchall():
                print(table[0])

    except Error as error:
        print("Error connecting to MySQL:", error)

    finally:
        if cursor is not None:
            cursor.close()

        if connection is not None and connection.is_connected():
            connection.close()
            print("\nMySQL Connection Closed.")


if __name__ == "__main__":
    main()
