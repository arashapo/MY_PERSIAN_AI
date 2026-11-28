"""Example plugin template."""


def register(api):
    def hello(name="کاربر"):
        return f"سلام {name}!"

    api.register_tool(
        "hello",
        hello,
        description="Returns a Persian greeting.",
    )
