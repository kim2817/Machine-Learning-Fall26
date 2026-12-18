"""Booking input form shared by the classification and regression pages.

Only fields known when the booking is made are asked for, plus the task-specific extras each model uses.
"""
from datetime import date

import streamlit as st

import config
from utils import load_csv


@st.cache_data
def _options():
    df = load_csv(config.CLEAN_DATA, dtype={"Agent": str})
    cols = ["Meal", "Country", "MarketSegment", "DistributionChannel", "CustomerType", "DepositType",
            "ReservedRoomType", "AssignedRoomType", "Agent"]
    opts = {c: df[c].value_counts().index.tolist() for c in cols}   # most common first = default
    opts["Agent"] = ["0"] + [a for a in opts["Agent"] if a != "0"]   # "0" (no agent) first, then by frequency
    return opts


def booking_form(key, extras=()):
    """Render the form; returns the booking dict when submitted, else None.

    extras: any of "classification" (fields only the classifier uses) or "regression".
    """
    opts = _options()
    with st.form(key):
        st.markdown("**Stay**")
        a, b, c, d = st.columns(4)
        arrival = a.date_input("Arrival date", date(2017, 8, 15), min_value=date(2015, 7, 1),
                               max_value=date(2019, 12, 31), key=f"{key}_arrival",
                               help="The training data covers July 2015 to August 2017.")
        lead = b.number_input("Lead time (days)", 0, 750, 60, key=f"{key}_lead",
                              help="Days between making the booking and arrival.")
        weekend = c.number_input("Weekend nights", 0, 20, 1, key=f"{key}_we")
        week = d.number_input("Week nights", 0, 50, 2, key=f"{key}_wk")

        st.markdown("**Guests**")
        a, b, c, d = st.columns(4)
        adults = a.number_input("Adults", 1, 4, 2, key=f"{key}_ad")
        children = b.number_input("Children", 0, 3, 0, key=f"{key}_ch")
        babies = c.number_input("Babies", 0, 2, 0, key=f"{key}_ba")
        country = d.selectbox("Country", opts["Country"], key=f"{key}_Country")

        st.markdown("**Booking**")
        a, b, c, d = st.columns(4)
        segment = a.selectbox("Market segment", opts["MarketSegment"], key=f"{key}_MarketSegment")
        channel = b.selectbox("Distribution channel", opts["DistributionChannel"], key=f"{key}_DistributionChannel")
        customer = c.selectbox("Customer type", opts["CustomerType"], key=f"{key}_CustomerType")
        deposit = d.selectbox("Deposit type", opts["DepositType"], key=f"{key}_DepositType")

        a, b, c, d = st.columns(4)
        meal = a.selectbox("Meal", opts["Meal"], key=f"{key}_Meal")
        room = b.selectbox("Reserved room type", sorted(opts["ReservedRoomType"]), key=f"{key}_ReservedRoomType")
        agent = c.selectbox("Agent ID", opts["Agent"], key=f"{key}_Agent", help='"0" = booked without a travel agent.')
        company = d.checkbox("Booked through a company", key=f"{key}_company")

        st.markdown("**Guest history**")
        a, b, c, _ = st.columns(4)
        repeated = a.checkbox("Repeated guest", key=f"{key}_rep")
        prev_cancel = b.number_input("Previous cancellations", 0, 30, 0, key=f"{key}_pc")
        prev_ok = c.number_input("Previous bookings not canceled", 0, 80, 0, key=f"{key}_pn")

        booking = {
            "arrival_date": arrival, "LeadTime": int(lead),
            "StaysInWeekendNights": int(weekend), "StaysInWeekNights": int(week),
            "Adults": int(adults), "Children": int(children), "Babies": int(babies),
            "Meal": meal, "Country": country, "MarketSegment": segment, "DistributionChannel": channel,
            "IsRepeatedGuest": int(repeated), "PreviousCancellations": int(prev_cancel),
            "PreviousBookingsNotCanceled": int(prev_ok), "ReservedRoomType": room,
            "DepositType": deposit, "Agent": agent, "CustomerType": customer, "HasCompany": int(company),
        }

        if "classification" in extras:
            st.markdown("**Used by the classifier only**")
            a, b, c, d, e = st.columns(5)
            booking["AssignedRoomType"] = a.selectbox("Assigned room type", sorted(opts["AssignedRoomType"]),
                                                      key=f"{key}_AssignedRoomType")
            booking["BookingChanges"] = int(b.number_input("Booking changes", 0, 20, 0, key=f"{key}_bc"))
            booking["DaysInWaitingList"] = int(c.number_input("Days on waiting list", 0, 400, 0, key=f"{key}_wl"))
            booking["TotalOfSpecialRequests"] = int(d.number_input("Special requests", 0, 5, 0, key=f"{key}_sr"))
            booking["ADR"] = float(e.number_input("ADR (€)", 0.0, 600.0, 100.0, step=5.0, key=f"{key}_adr"))

        if "regression" in extras:
            st.markdown("**Used by the regressor only**")
            a, _, _, _ = st.columns(4)
            booking["OnBooks"] = int(a.number_input(
                "Bookings already on the books", 0, 500, st.session_state.get("onbooks_default", 60),
                key=f"{key}_ob",
                help="Non-canceled bookings for the same arrival date that existed when this booking was made "
                     "(a demand signal computed from earlier bookings)."))

        submitted = st.form_submit_button("Predict", type="primary")
    if submitted and weekend + week == 0:
        st.error("A booking needs at least one night.")
        return None
    return booking if submitted else None
