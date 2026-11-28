image model__texture = Solid("#fff")
init python:
    def model__depth_overlay(mode):
        """2D weather must not punch holes in later sprites or disable scenery occlusion."""
        def plane(color, z, **properties):
            return Transform(Solid(color), xysize=(32, 32), zpos=z, zzoom=True, **properties)

        children = [plane("#000", -100)]
        if mode == "background":
            children += [plane("#0000ff80", 30, gl_depth_test=False), plane("#f00", 0)]
        elif mode == "foreground":
            children += [plane("#f00", 20), plane("#0000ff80", 30, gl_depth_test=False)]
        else:
            children += [plane("#f00", 20), plane("#0000ff80", 30, gl_depth_test=False), plane("#0f0", 0)]
        scene = Transform(Fixed(*children, xysize=(32, 32)), xysize=(32, 32),
            perspective=(1, 100, 1000), gl_depth=True)
        return tuple(renpy.render_to_surface(scene, 32, 32, resize=False).get_at((16, 16)))[:3]


default model__image = "model__texture"


screen model__dynamic_texture():
    tag menu

    default model = Model().texture(
        DynamicImage("[model__image]"),
        fit=True,
        texture_wrap=(renpy.uguu.GL_REPEAT, renpy.uguu.GL_CLAMP_TO_EDGE))

    add model:
        xysize (100, 100)
        align (0.5, 0.5)


testsuite model:
    after testcase:
        run ShowMenu("main_menu")

    testcase depth_overlay_preserves_sprites:
        assert eval model__depth_overlay("background") == (255, 0, 0)
        $ foreground = model__depth_overlay("foreground")
        assert eval 120 <= foreground[0] <= 135 and foreground[1] == 0 and 120 <= foreground[2] <= 135
        assert eval model__depth_overlay("restored") == foreground

    testcase dynamic_texture_transition:
        description "GH-7430: Transitions can copy a Model with a DynamicImage texture."

        run ShowMenu("model__dynamic_texture")
        pause 0.1
        assert screen "model__dynamic_texture"
        $ renpy.transition(Dissolve(0.1))
        run ShowMenu("main_menu")
        pause 0.1
        assert screen "main_menu"
