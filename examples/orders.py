"""주문 기록 CSV를 학습용 표, 도시별 통계, 비싼 주문 순서로 만든다.

    uv run python examples/orders.py orders.csv

필요한 열: customer, city, price, discount, quantity, member
"""

import sys

import gpuprep as gpp
from gpuprep import col, when


def features(orders):
    """주문마다 한 행. 같은 고객의 바로 앞 주문 금액도 붙인다."""
    paid = col("price") * col("quantity") * (1 - col("discount"))
    return orders.filter(col("quantity") > 0).select(
        "customer",
        "city",
        paid=paid,
        previous_paid=paid.previous("customer"),
        is_big=paid > 100_000,
        grade=when(col("member"), "member", "guest"),
    )


def by_city(orders):
    return orders.group_by("city").agg(
        orders=gpp.count(),
        sales=(col("price") * col("quantity")).sum(),
        average_discount=col("discount").mean(),
    )


def most_expensive(orders):
    """비싼 주문부터. 그 도시의 평균 가격을 옆에 붙인다."""
    average = orders.group_by("city").agg(city_average=col("price").mean())
    return orders.join(average, on="city", how="left").sort("price", descending=True)


if __name__ == "__main__":
    orders = gpp.read(sys.argv[1])
    features(orders).write("features.parquet", overwrite=True)
    by_city(orders).write("by_city.csv", overwrite=True)
    most_expensive(orders).write("most_expensive.parquet", overwrite=True)
