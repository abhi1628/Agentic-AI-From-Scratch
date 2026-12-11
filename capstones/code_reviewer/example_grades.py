import os
import json


def average(marks):
    total = 0
    for m in marks:
        total += m
    return total / len(marks)


def grade(pct):
    if pct > 90:
        return "O"
    elif pct > 80:
        return "A+"
    return "A"


def add_student(name, records=[]):
    records.append(name)
    return records


def load(path):
    try:
        return json.load(open(path))
    except:
        return None


if average([50, 60]) == None:
    print("no marks")
