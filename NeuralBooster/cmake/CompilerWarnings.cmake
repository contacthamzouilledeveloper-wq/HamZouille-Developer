function(set_neural_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /EHsc /utf-8 /Zc:__cplusplus /Zc:inline /MP /wd4100 /wd4201 /wd4324>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /Oi /GL /DNDEBUG>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 --use_fast_math -DNDEBUG>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/MD$<$<CONFIG:Debug>:d>,/EHsc,/utf-8>
        )
        target_link_options(${target_name} PRIVATE
            $<$<CONFIG:Release>:/LTCG /OPT:REF /OPT:ICF>
        )
    endif()
endfunction()
