
default rel
extern ExitProcess
extern printf

section .data
    x     dd 2.0, 3.0
    w     dd 0.5, 0.2
    b     dd 0.1
    y     dd 4.0
    lr    dd 0.001
    scale dd 1000.0

    fmt_pred db "Prediction: %.8f", 10, 0
    fmt_loss db "Loss: %.8f", 10, 0
    fmt_w    db "Weight %d: %.8f", 10, 0
    fmt_b    db "Bias: %.8f", 10, 0

section .text
    global main

main:
    sub rsp, 40

    ;epochs
    mov rbx, 1000

_train_loop:
    lea rcx, [w]
    lea rdx, [x]
    lea r8,  [b]
    mov r9,  2
    mov eax, [y]
    mov dword [rsp + 20h], eax
    call Ahead

    dec rbx
    jnz _train_loop

    call PrintResults

    xor ecx, ecx
    call ExitProcess


Ahead:
    ;w x b len y
    push r15
    push r14
    push r13
    push r12
    sub rsp, 40

    ;xmm2 is loss
    ;xmm1 is error
    ;xmm0 is p

    mov r15, rcx
    mov r14, rdx
    mov r13, r8
    mov r12, r9

    ;everything is already in registers
    call forward

    ;xmm0 contains p
    movaps xmm1, xmm0

    ;error
    subss xmm1, [rsp + 70h]

    ;loss
    movaps xmm2, xmm1
    mulss xmm2, xmm2

    mov edx, __float32__(2.0)
    movd xmm4, edx

    ;2*error
    mulss xmm4, xmm1
    mulss xmm4, [lr]

    xor rax, rax

_loop1:
    cmp rax, r12
    jge _exit1

    movaps xmm3, xmm4

    ;*x
    mulss xmm3, [r14 + rax*4]

    ;update weight
    movss xmm0, [r15 + rax*4]
    subss xmm0, xmm3
    movss [r15 + rax*4], xmm0

    inc rax
    jmp _loop1

_exit1:
    movss xmm0, [r13]
    subss xmm0, xmm4
    movss [r13], xmm0

    movaps xmm0, xmm2

    add rsp, 40
    pop r12
    pop r13
    pop r14
    pop r15
    ret


forward:
    ;w x b and len
    xorps xmm0, xmm0
    xor rax, rax

_loop:
    cmp rax, r9
    jge _exit

    movss xmm1, [rcx + rax*4]
    mulss xmm1, [rdx + rax*4]
    addss xmm0, xmm1

    inc rax
    jmp _loop

_exit:
    addss xmm0, [r8]
    ret


PrintResults:
    push rbx
    sub rsp, 48

    ;Final forward pass
    lea rcx, [w]
    lea rdx, [x]
    lea r8,  [b]
    mov r9, 2
    call forward

    ;Preserve prediction
    movss [rsp + 32], xmm0

    ;Print prediction
    cvtss2sd xmm1, xmm0
    movq rdx, xmm1
    lea rcx, [fmt_pred]
    call printf

    ;Calculate final loss
    movss xmm0, [rsp + 32]
    subss xmm0, [y]
    mulss xmm0, xmm0

    ;Print loss
    cvtss2sd xmm1, xmm0
    movq rdx, xmm1
    lea rcx, [fmt_loss]
    call printf

    ;Print weights
    xor ebx, ebx

_print_weights:
    cmp ebx, 2
    jge _print_bias

    lea rax, [w]
    movss xmm2, [rax + rbx*4]
    cvtss2sd xmm2, xmm2
    movq r8, xmm2

    mov edx, ebx
    lea rcx, [fmt_w]
    call printf

    inc ebx
    jmp _print_weights

_print_bias:
    cvtss2sd xmm1, [b]
    movq rdx, xmm1
    lea rcx, [fmt_b]
    call printf

    add rsp, 48
    pop rbx
    ret
